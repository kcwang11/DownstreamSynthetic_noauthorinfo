"""Fit the joint DDPM and draw the release, independent pilot and diagnostic samples."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("joint")
    raise SystemExit

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from data.prepare import TabularSample
from run import case_key, data_file, housing_seed, logs, settings, write

HIDDEN_LAYERS = 3
HIDDEN_WIDTH = 128
DIFFUSION_STEPS = 200
VARIANCE_START = 1.0e-4
VARIANCE_END = 2.0e-2
PUBLICATION_ADAM_UPDATES = 5_000  # The joint pilot selected 20,000 updates. The reported fits used 5,000.
PUBLICATION_LEARNING_RATE = 2.0e-3
PUBLICATION_BATCH_SIZE = 512


@dataclass(frozen=True)
class DdpmSettings:
    time_embedding_dimension: int = 32
    time_embedding_max_frequency: float = 1_000.0
    prediction_target: str = "epsilon"
    weight_initialization: str = "Xavier uniform weights; zero biases"
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1.0e-8
    adam_weight_decay: float = 0.0
    adam_amsgrad: bool = False
    cosine_decay: str = "half-cosine from multiplier 1 at update 0 to 0 at final update"
    reverse_variance: str = "posterior"
    sampling_algorithm: str = "ancestral DDPM"
    sampling_initialization: str = "standard Gaussian"
    denoised_transform: str = "identity; no clipping"
    standardization: str = "training means and ddof=0 coordinate SDs"
    optimization_updates: int = PUBLICATION_ADAM_UPDATES
    device: str = "cpu"
    dtype: str = "float32"
    use_amp: bool = False
    compile_model: bool = False
    float32_matmul_precision: str | None = None


class _TimeEmbedding(nn.Module):
    def __init__(self, dimension: int, maximum_frequency: float):
        super().__init__()
        self.dimension = dimension
        frequencies = torch.exp(torch.linspace(0.0, np.log(maximum_frequency), dimension // 2))
        self.register_buffer("frequencies", frequencies)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        scaled = timestep.float() / float(DIFFUSION_STEPS - 1)
        angles = 2.0 * torch.pi * scaled[:, None] * self.frequencies[None, :]
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)


class _FiveDimensionalDenoiser(nn.Module):
    def __init__(self, settings: DdpmSettings):
        super().__init__()
        self.embedding = _TimeEmbedding(
            settings.time_embedding_dimension, settings.time_embedding_max_frequency
        )
        layers: list[nn.Module] = []
        width = 5 + settings.time_embedding_dimension
        for _ in range(HIDDEN_LAYERS):
            layers.extend((nn.Linear(width, HIDDEN_WIDTH), nn.SiLU()))
            width = HIDDEN_WIDTH
        layers.append(nn.Linear(HIDDEN_WIDTH, 5))
        self.network = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((values, self.embedding(timestep)), dim=1))


@dataclass
class DdpmGenerator:
    model: nn.Module
    location: np.ndarray
    scale: np.ndarray
    betas: torch.Tensor
    alpha_bars: torch.Tensor
    settings: DdpmSettings
    training_losses: list[float]

    @torch.no_grad()
    def generate(self, size: int, seed: int) -> TabularSample:
        device = torch.device(self.settings.device)
        generator = torch.Generator(device=device).manual_seed(seed)
        current = torch.randn((size, 5), generator=generator, device=device)
        alphas = 1.0 - self.betas
        for step in range(DIFFUSION_STEPS - 1, -1, -1):
            timestep = torch.full((size,), step, device=device, dtype=torch.long)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=self.settings.use_amp,
            ):
                epsilon = self.model(current, timestep)
            alpha_bar = self.alpha_bars[step]
            x0 = (current - torch.sqrt(1.0 - alpha_bar) * epsilon) / torch.sqrt(alpha_bar)
            previous = self.alpha_bars[step - 1] if step else torch.ones((), device=device)
            beta = self.betas[step]
            mean = (
                torch.sqrt(previous) * beta / (1.0 - alpha_bar) * x0
                + torch.sqrt(alphas[step]) * (1.0 - previous) / (1.0 - alpha_bar) * current
            )
            if step:
                variance = beta * (1.0 - previous) / (1.0 - alpha_bar)
                current = mean + torch.sqrt(variance) * torch.randn(
                    current.shape, generator=generator, device=device
                )
            else:
                current = mean
        if not torch.all(torch.isfinite(current)):
            raise ValueError("DDPM sampling produced nonfinite values")
        matrix = current.cpu().numpy() * self.scale + self.location
        return TabularSample.from_matrix_xy_z(matrix)


def fit_ddpm_generator(
    sample: TabularSample, seed: int, settings: DdpmSettings, *, denoiser_factory=None
) -> DdpmGenerator:
    if settings.prediction_target != "epsilon":
        raise ValueError("this configured experiment uses the explicitly recorded epsilon target")
    device = torch.device(settings.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if settings.use_amp and device.type != "cuda":
        raise ValueError("float16 AMP is supported only when device='cuda'")
    if settings.float32_matmul_precision is not None:
        torch.set_float32_matmul_precision(settings.float32_matmul_precision)
    matrix = sample.matrix_xy_z()
    location = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0, ddof=0)
    data = torch.as_tensor((matrix - location) / scale, dtype=torch.float32, device=device)
    fork_devices = [] if device.type == "cpu" else [device.index or 0]
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        model = (
            _FiveDimensionalDenoiser(settings)
            if denoiser_factory is None
            else denoiser_factory(settings)
        ).to(device)
        for module in model.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    if settings.compile_model:
        model = torch.compile(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=PUBLICATION_LEARNING_RATE,
        betas=settings.adam_betas,
        eps=settings.adam_epsilon,
        weight_decay=settings.adam_weight_decay,
        amsgrad=settings.adam_amsgrad,
    )
    betas = torch.linspace(VARIANCE_START, VARIANCE_END, DIFFUSION_STEPS, device=device)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    rng = torch.Generator(device=device).manual_seed(seed)
    loss_tensors: list[torch.Tensor] = []
    scaler = torch.amp.GradScaler("cuda", enabled=settings.use_amp)
    model.train()
    for update in range(settings.optimization_updates):
        denominator = max(1, settings.optimization_updates - 1)
        multiplier = 0.5 * (1.0 + np.cos(np.pi * update / denominator))
        for group in optimizer.param_groups:
            group["lr"] = PUBLICATION_LEARNING_RATE * multiplier
        indices = torch.randint(
            data.shape[0], (PUBLICATION_BATCH_SIZE,), generator=rng, device=device
        )
        timestep = torch.randint(
            DIFFUSION_STEPS, (PUBLICATION_BATCH_SIZE,), generator=rng, device=device
        )
        clean = data[indices]
        noise = torch.randn(clean.shape, generator=rng, device=device)
        alpha_bar = alpha_bars[timestep, None]
        noisy = torch.sqrt(alpha_bar) * clean + torch.sqrt(1.0 - alpha_bar) * noise
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=settings.use_amp,
        ):
            loss = torch.mean((model(noisy, timestep) - noise) ** 2)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_tensors.append(loss.detach())
    stacked_losses = torch.stack(loss_tensors)
    if not torch.all(torch.isfinite(stacked_losses)):
        raise ValueError("DDPM training produced a nonfinite loss")
    losses = stacked_losses.cpu().tolist()
    return DdpmGenerator(model.eval(), location, scale, betas, alpha_bars, settings, losses)


@torch.no_grad()
def epsilon_losses(
    model, matrix, location, scale, alpha_bars, *, draws, seed, batch_size=4096, steps=None
):
    """Return [noise draw, timestep, record] MSE, averaged over model coordinates.

    Every record gets every selected timestep. Fresh Gaussian noise is drawn for
    each evaluation; only the saved TRAINING transformation is applied to test.
    A private RNG leaves training/global random streams untouched.
    """
    device = alpha_bars.device
    data = torch.as_tensor((matrix - location) / scale, dtype=torch.float32, device=device)
    if steps is None:
        steps = np.arange(len(alpha_bars))
    steps = np.asarray(steps, dtype=int)
    rng = torch.Generator(device=device).manual_seed(seed)
    losses = np.empty((draws, len(steps), len(data)), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        # Flatten timestep x record to avoid thousands of small GPU calls.
        for draw in range(draws):
            output = losses[draw].reshape(-1)
            for start in range(0, len(steps) * len(data), batch_size):
                flat = torch.arange(start, min(start + batch_size, len(output)), device=device)
                timestep = torch.as_tensor(steps, device=device)[flat // len(data)]
                clean = data[flat % len(data)]
                noise = torch.randn(clean.shape, generator=rng, device=device)
                alpha = alpha_bars[timestep, None]
                noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
                loss = ((model(noisy, timestep) - noise) ** 2).mean(1)
                output[start : start + len(flat)] = loss.cpu().numpy()
    finally:
        model.train(was_training)
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite diagnostic loss")
    return losses


def generate(n, r):
    folder = logs("joint") / case_key(n, r)
    folder.mkdir(parents=True, exist_ok=True)
    spec = settings("fit_seeds")[case_key(n, r)]
    m = 20 * n
    with np.load(data_file(n, r)) as samples:
        train = samples["train"]
        held = np.vstack((samples["test"], samples["other"]))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model = fit_ddpm_generator(
        TabularSample.from_matrix_xy_z(train),
        housing_seed(n, r, 0, 10),
        DdpmSettings(device="cpu", float32_matmul_precision="high"),
    )
    seeds = spec["generation_seeds"]
    diagnostic = np.vstack(
        [
            model.generate(min(4096, 20000 - i * 4096), ss).matrix_xy_z()
            for i, ss in enumerate(seeds)
        ]
    )
    np.savez(
        folder / "joint.npz",
        release=model.generate(m, spec["ordinary_release_seed"]).matrix_xy_z(),
        pilot=model.generate(m, spec["pilot_seed"]).matrix_xy_z(),
        diagnostic=diagnostic,
    )

    noise = spec
    losses = {}
    for split, data in (("train", train), ("test", held)):
        torch.set_float32_matmul_precision("highest" if split == "test" else "high")
        values = epsilon_losses(
            model.model,
            data,
            model.location,
            model.scale,
            model.alpha_bars,
            draws=4,
            seed=noise["loss_" + split + "_seed"],
        )
        losses[split + "_mse"] = float(values.astype(float).mean())
    write(folder / "joint_loss.json", losses)
