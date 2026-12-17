"""Fit the CPU joint DDPM and generate the shared release, calibration pilot and diagnostic sample."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("joint")
    raise SystemExit

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
import torch
from data.prepare import values
from run import (
    LOCAL_DATA,
    SPLITS,
    VERIFY,
    archive,
    case_key,
    data_file,
    logs,
    ncseed,
    read,
    settings,
    write,
)
from torch import nn


def decode_z(z, groups):
    z = z.copy()
    z[:, :4] = np.clip(z[:, :4], 0, 1)
    for group in groups:
        # Nearest of the reference-coded legal categorical vertices.
        block = z[:, group]
        vertices = np.vstack((np.zeros(len(group)), np.eye(len(group))))
        distance = ((block[:, None, :] - vertices[None, :, :]) ** 2).sum(2)
        z[:, group] = vertices[distance.argmin(1)]
    return z


class Denoiser(nn.Module):
    def __init__(self, dimension, width):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, np.log(1000), 16)))
        self.net = nn.Sequential(
            nn.Linear(dimension + 32, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, dimension),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        a = 2 * torch.pi * t[:, None].float() / 199 * self.frequencies[None, :]
        return self.net(torch.cat((x, torch.sin(a), torch.cos(a)), dim=1))


@dataclass
class DDPM:
    net: object
    location: np.ndarray
    scale: np.ndarray
    betas: object
    bars: object
    groups: list

    @torch.no_grad()
    def generate(self, size, seed):
        result = []
        rng = torch.Generator().manual_seed(int(seed))
        for first in range(0, size, 8192):
            current = torch.randn((min(8192, size - first), len(self.location)), generator=rng)
            for step in reversed(range(len(self.betas))):
                eps = self.net(current, torch.full((len(current),), step, dtype=torch.long))
                bar, beta = self.bars[step], self.betas[step]
                x0 = (current - torch.sqrt(1 - bar) * eps) / torch.sqrt(bar)
                previous = self.bars[step - 1] if step else torch.tensor(1.0)
                current = (
                    torch.sqrt(previous) * beta / (1 - bar) * x0
                    + torch.sqrt(1 - beta) * (1 - previous) / (1 - bar) * current
                )
                if step:
                    current += torch.sqrt(beta * (1 - previous) / (1 - bar)) * torch.randn(
                        current.shape, generator=rng
                    )
            result.append(current.numpy().astype(float) * self.scale + self.location)
        values = np.vstack(result)
        values[:, 3:] = decode_z(values[:, 3:], self.groups)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite DDPM release")
        return values


def fit_ddpm(values, config, seed, groups):
    location, scale = values.mean(0), values.std(0)
    scale = np.where(scale > 1e-8, scale, 1)
    data = torch.tensor((values - location) / scale, dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(int(seed))
        net = Denoiser(values.shape[1], config["width"])
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    betas = torch.linspace(1e-4, 0.02, 200)
    bars = torch.cumprod(1 - betas, dim=0)
    rng = torch.Generator().manual_seed(int(seed))
    for step in range(config["updates"]):
        batch = data[torch.randint(len(data), (512,), generator=rng)]
        t = torch.randint(200, (len(batch),), generator=rng)
        noise = torch.randn(batch.shape, generator=rng)
        noisy = torch.sqrt(bars[t, None]) * batch + torch.sqrt(1 - bars[t, None]) * noise
        loss = ((net(noisy, t) - noise) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.param_groups[0]["lr"] = (
            config["lr"] * 0.5 * (1 + math.cos(math.pi * step / max(config["updates"] - 1, 1)))
        )
        optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite diffusion loss")
    return DDPM(net.eval(), location, scale, betas, bars, groups)


def energy_score(first, second, seed=0):
    # Proper multivariate distribution score, evaluated after categorical decoding.
    # Independent half-pairs estimate E||G-G'|| without a quadratic matrix.
    rng = np.random.default_rng(seed)
    a = first[rng.integers(len(first), size=2048)]
    b = first[rng.integers(len(first), size=2048)]
    y = second[rng.integers(len(second), size=2048)]
    return float(
        np.linalg.norm(a - y, axis=1).mean() - 0.5 * np.linalg.norm(a - b, axis=1).mean()
    )


class RegularizedDenoiser(nn.Module):
    def __init__(self, dimension, width, dropout):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, np.log(1000), 16)))
        layers = []
        features = dimension + 32
        for _ in range(3):
            layers.extend((nn.Linear(features, width), nn.SiLU(), nn.Dropout(dropout)))
            features = width
        layers.append(nn.Linear(width, dimension))
        self.net = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x, t):
        angles = 2 * torch.pi * t[:, None].float() / 199 * self.frequencies[None, :]
        return self.net(torch.cat((x, torch.sin(angles), torch.cos(angles)), 1))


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


def seed(*args):
    return ncseed(2100, *args)


def new_model(dimension, config, random_seed):
    with torch.random.fork_rng():
        torch.manual_seed(random_seed)
        net = (
            Denoiser(dimension, config["width"])
            if config["dropout"] == 0
            else RegularizedDenoiser(dimension, config["width"], config["dropout"])
        )
    return net


def fit_checkpoints(train, config, random_seed, checkpoints, callback=None):
    location = train.mean(0)
    scale = np.where(train.std(0) > 1e-8, train.std(0), 1.0)
    data = torch.tensor((train - location) / scale, dtype=torch.float32)
    net = new_model(train.shape[1], config, random_seed)
    opt = (torch.optim.Adam if config["optimizer"] == "Adam" else torch.optim.AdamW)(
        net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    betas = torch.linspace(1e-4, 0.02, 200)
    bars = torch.cumprod(1 - betas, 0)
    rng = torch.Generator().manual_seed(random_seed)
    groups = json.loads((LOCAL_DATA / "cohort_manifest.json").read_text())[
        "categorical_z_groups"
    ]
    # Dropout has its own deterministic global stream, isolated from callers.
    with torch.random.fork_rng():
        torch.manual_seed(seed(random_seed, 90))
        for update in range(1, max(checkpoints) + 1):
            net.train()
            batch = data[torch.randint(len(data), (512,), generator=rng)]
            t = torch.randint(200, (512,), generator=rng)
            noise = torch.randn(batch.shape, generator=rng)
            noisy = bars[t, None].sqrt() * batch + (1 - bars[t, None]).sqrt() * noise
            opt.zero_grad(set_to_none=True)
            loss = (net(noisy, t) - noise).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            opt.param_groups[0]["lr"] = (
                config["lr"]
                * 0.5
                * (1 + math.cos(math.pi * (update - 1) / max(config["horizon"] - 1, 1)))
            )
            opt.step()
            if update in checkpoints:
                generator = DDPM(net.eval(), location, scale, betas, bars, groups)
                if callback is not None:
                    callback(update, generator)
    return DDPM(net.eval(), location, scale, betas, bars, groups)


def fit_case(g, n, r):
    key = case_key(g, n, r)
    folder = logs("joint") / key
    folder.mkdir(exist_ok=True, parents=True)
    config = settings("fit_settings")["groups"][f"g{g}_n{n}"]
    spec = settings("fit_seeds")[key]
    m = 20 * n
    train = np.load(data_file(g, n, r))["train"]
    data = LOCAL_DATA
    groups = read(data / "cohort_manifest.json")["categorical_z_groups"]
    model_seed = ncseed(302, r, n, g - 1, 0)
    # The reported fits used 40,000 updates at n=500 and 2,000, and 20,000 at n=8,000.
    if n < 8000:
        choice = config["joint"]
        joint = fit_checkpoints(train, choice["config"], model_seed, [choice["updates"]])
    else:
        joint = fit_ddpm(train, config["joint"]["config"], model_seed, groups)
    dia_seed = spec["generation_seed"]
    np.savez(
        folder / "joint.npz",
        release=joint.generate(m, ncseed(310, r, n, m, g - 1)),
        pilot=joint.generate(m, ncseed(312, r, n, m, g - 1)),
        diagnostic=joint.generate(20000, dia_seed),
    )

    noise = spec
    # The joint NHANES model used the original holdout order for denoising.
    cohort = np.load(data / "cohort.npz")
    ids = read(SPLITS / "nhanes_native_holdouts.json")[str(r)]
    hold = values(cohort, ids, g - 1)
    losses = {}
    for split, data in (("train", train), ("test", hold)):
        loss = epsilon_losses(
            joint.net,
            data,
            joint.location,
            joint.scale,
            joint.bars,
            draws=4,
            seed=noise["loss_" + split + "_seed"],
        )
        losses[split + "_mse"] = float(loss.astype(float).mean())
    write(folder / "joint_loss.json", losses)

    if VERIFY:
        case = spec["case"]
        archived = next(
            row
            for row in read(archive("groupsort") / "groupsort_cases.json")
            if row["case"] == case
        )
        matrix = np.load(folder / "joint.npz")["release"]
        if (
            hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
            != archived["release_sha256"]
        ):
            raise ValueError(
                f"Joint synthetic sample differs from the recorded sample for {case}"
            )
