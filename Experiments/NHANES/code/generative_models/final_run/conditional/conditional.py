"""Fit the covariate and residual DDPMs and combine their draws with the fitted conditional means."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("conditional")
    raise SystemExit


import json
from dataclasses import dataclass

import numpy as np
import torch
from run import CPU_REPS, LOCAL_DATA, case_key, data_file, logs, read, run_gpu, seed, settings, write
from torch import nn


def betas(steps=200):
    t = np.arange(steps + 1, dtype=float) / steps
    a = np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
    return np.minimum(1 - a[1:] / a[:-1], 0.999)


class NoiseNetwork(nn.Module):
    def __init__(self, dimension, conditioning, width, dropout, steps=200):
        super().__init__()
        self.steps = steps
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, np.log(1000), 16)))
        self.register_buffer(
            "bars", torch.tensor(np.cumprod(1 - betas(steps)), dtype=torch.float32)
        )
        layers = []
        inputs = dimension + conditioning + 32
        for _ in range(3):
            layers.extend([nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(dropout)])
            inputs = width
        layers.append(nn.Linear(inputs, dimension))
        self.layers = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, x, t, z):
        angle = (
            2
            * torch.pi
            * t[:, None].float()
            / max(1, self.steps - 1)
            * self.frequencies[None, :]
        )
        correction = self.layers(torch.cat((x, z, torch.sin(angle), torch.cos(angle)), dim=1))
        return torch.sqrt(1 - self.bars[t, None]) * x + correction


@dataclass
class Diffusion:
    net: object
    location: np.ndarray
    scale: np.ndarray
    condition_location: np.ndarray
    condition_scale: np.ndarray
    config: dict
    groups: list

    @property
    def device(self):
        return next(self.net.parameters()).device

    def decode(self, x):
        if not self.config.get("marginal", False):
            return x
        x = np.clip(x, 0.0, 1.0)
        for group in self.groups:
            vertices = np.vstack((np.zeros(len(group)), np.eye(len(group))))
            distance = ((x[:, None, group] - vertices[None, :, :]) ** 2).sum(2)
            x[:, group] = vertices[distance.argmin(1)]
        return x

    @torch.no_grad()
    def generate(self, condition, seed, size=None, batch_size=8192):
        if condition is None:
            assert size is not None
            condition = np.empty((size, 0))
        size = len(condition)
        device = self.device
        rng = torch.Generator(device=device).manual_seed(int(seed))
        self.net.eval()
        b = torch.tensor(betas(self.config["steps"]), dtype=torch.float32, device=device)
        a = 1 - b
        bars = torch.cumprod(a, 0)
        out = []
        loc = torch.tensor(self.location, dtype=torch.float32, device=device)
        sd = torch.tensor(self.scale, dtype=torch.float32, device=device)
        lower = (0 - loc) / sd
        upper = (1 - loc) / sd
        for start in range(0, size, batch_size):
            z = torch.tensor(
                (condition[start : start + batch_size] - self.condition_location)
                / self.condition_scale,
                dtype=torch.float32,
                device=device,
            )
            x = torch.randn((len(z), len(loc)), generator=rng, device=device)
            for step in range(len(b) - 1, -1, -1):
                t = torch.full((len(x),), step, dtype=torch.long, device=device)
                eps = self.net(x, t, z)
                x0 = (x - torch.sqrt(1 - bars[step]) * eps) / torch.sqrt(bars[step])
                if self.config.get("marginal", False):
                    x0 = torch.maximum(torch.minimum(x0, upper), lower)
                previous = bars[step - 1] if step else torch.ones((), device=device)
                x = (
                    torch.sqrt(previous) * b[step] / (1 - bars[step]) * x0
                    + torch.sqrt(a[step]) * (1 - previous) / (1 - bars[step]) * x
                )
                if step:
                    x += torch.sqrt(b[step] * (1 - previous) / (1 - bars[step])) * torch.randn(
                        x.shape, generator=rng, device=device
                    )
            out.append((x * sd + loc).double().cpu().numpy())
        result = self.decode(np.vstack(out))
        assert np.isfinite(result).all()
        return result

    @torch.no_grad()
    def losses(self, values, condition, seed, draws=2, steps=None, batch_size=4096):
        if condition is None:
            condition = np.empty((len(values), 0))
        device = self.device
        self.net.eval()
        x = torch.tensor(
            (values - self.location) / self.scale, dtype=torch.float32, device=device
        )
        z = torch.tensor(
            (condition - self.condition_location) / self.condition_scale,
            dtype=torch.float32,
            device=device,
        )
        bars = torch.tensor(
            np.cumprod(1 - betas(self.config["steps"])), dtype=torch.float32, device=device
        )
        indices = np.arange(len(bars)) if steps is None else np.asarray(steps)
        rng = torch.Generator(device=device).manual_seed(int(seed))
        out = np.empty((draws, len(indices), len(x)), dtype=np.float32)
        for d in range(draws):
            flat = out[d].reshape(-1)
            for start in range(0, len(flat), batch_size):
                at = torch.arange(start, min(start + batch_size, len(flat)), device=device)
                t = torch.tensor(indices, device=device)[at // len(x)]
                row = at % len(x)
                noise = torch.randn((len(at), x.shape[1]), generator=rng, device=device)
                alpha = bars[t, None]
                noisy = torch.sqrt(alpha) * x[row] + torch.sqrt(1 - alpha) * noise
                flat[start : start + len(at)] = (
                    ((self.net(noisy, t, z[row]) - noise) ** 2).mean(1).cpu().numpy()
                )
        assert np.isfinite(out).all()
        return out

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            location=self.location,
            scale=self.scale,
            condition_location=self.condition_location,
            condition_scale=self.condition_scale,
            metadata=np.array(json.dumps(dict(config=self.config, groups=self.groups))),
            **{k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()},
        )

    @classmethod
    def load(cls, path, device="cpu"):
        with np.load(path) as d:
            meta = json.loads(str(d["metadata"]))
            c = meta["config"]
            net = NoiseNetwork(
                len(d["location"]),
                len(d["condition_location"]),
                c["width"],
                c["dropout"],
                c["steps"],
            )
            net.load_state_dict({k: torch.from_numpy(d[k].copy()) for k in net.state_dict()})
            return cls(
                net.to(device).eval(),
                d["location"].copy(),
                d["scale"].copy(),
                d["condition_location"].copy(),
                d["condition_scale"].copy(),
                c,
                meta["groups"],
            )


def fit_diffusion(
    values, condition, config, seed, checkpoints, callback, groups=None, device="cuda"
):
    if condition is None:
        condition = np.empty((len(values), 0))
    location = values.mean(0)
    scale = np.where(values.std(0) > 1e-8, values.std(0), 1.0)
    zloc = condition.mean(0)
    zscale = np.where(condition.std(0) > 1e-8, condition.std(0), 1.0)
    x = torch.tensor((values - location) / scale, dtype=torch.float32, device=device)
    z = torch.tensor((condition - zloc) / zscale, dtype=torch.float32, device=device)
    bars = torch.tensor(
        np.cumprod(1 - betas(config["steps"])), dtype=torch.float32, device=device
    )
    with torch.random.fork_rng(devices=[0] if str(device).startswith("cuda") else []):
        torch.manual_seed(int(seed))
        net = NoiseNetwork(
            values.shape[1],
            condition.shape[1],
            config["width"],
            config["dropout"],
            config["steps"],
        ).to(device)
        model = Diffusion(net, location, scale, zloc, zscale, dict(config), groups or [])
        opt = torch.optim.AdamW(
            net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )
        rng = torch.Generator(device=device).manual_seed(int(seed) + 1)
        for u in range(1, max(checkpoints) + 1):
            net.train()
            ix = torch.randint(len(x), (512,), generator=rng, device=device)
            t = torch.randint(config["steps"], (len(ix),), generator=rng, device=device)
            noise = torch.randn((len(ix), x.shape[1]), generator=rng, device=device)
            alpha = bars[t, None]
            loss = (
                (
                    net(torch.sqrt(alpha) * x[ix] + torch.sqrt(1 - alpha) * noise, t, z[ix])
                    - noise
                )
                ** 2
            ).mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.param_groups[0]["lr"] = (
                config["lr"]
                * 0.5
                * (1 + np.cos(np.pi * (u - 1) / max(1, config["horizon"] - 1)))
            )
            opt.step()
            if u in checkpoints:
                net.eval()
                callback(u, model)
        return model


from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def build(config, n, continuous, seed):
    c = dict(config)
    c.pop("family", None)
    return HistGradientBoostingRegressor(**c, early_stopping=False, random_state=seed)


def fit_means(matrix, configs, seed):
    k = 2 if matrix.shape[1] == 5 else 3
    z = matrix[:, k:]
    continuous = 3 if k == 2 else 4
    prediction = np.empty((len(matrix), k))
    means = []
    for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(z)):
        for j, c in enumerate(configs):
            prediction[b, j] = (
                build(c, len(a), continuous, (seed + 17 * fold + j) % 2147483647)
                .fit(z[a], matrix[a, j])
                .predict(z[b])
            )
    for j, c in enumerate(configs):
        means.append(
            build(c, len(z), continuous, (seed + 171 + j) % 2147483647).fit(z, matrix[:, j])
        )
    return means, matrix[:, :k] - prediction


def generate(stage, g, n, r, device="cuda"):
    k = 3
    key = case_key(g, n, r)
    folder = logs("conditional") / key
    folder.mkdir(parents=True, exist_ok=True)
    spec = settings("fit_seeds")[key]
    s = settings("fit_settings")["groups"][f"g{g}_n{n}"]["conditional"]
    m = 20 * n
    with np.load(data_file(g, n, r)) as samples:
        train = samples["train"]
        held = np.vstack((samples["test"], samples["other"]))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    groups = read(LOCAL_DATA / "cohort_manifest.json")["categorical_z_groups"]
    if stage == "z":
        fit_diffusion(
            train[:, k:],
            None,
            s["z_config"],
            seed(12, int(bool(g)), n, r),
            [s["z_updates"]],
            lambda u, model: model.save(folder / "z_model.npz"),
            groups,
            device=device,
        )
        model = Diffusion.load(folder / "z_model.npz", device)
        np.savez(
            folder / "z.npz",
            release=model.generate(None, spec["release_z_seed"], size=m),
            diagnostic=model.generate(None, spec["diagnostic_z_seed"], size=20000),
        )
    elif stage == "response":
        a = np.load(folder / "response_inputs.npz")
        fit_diffusion(
            a["target"],
            train[:, k:],
            s["response_config"],
            seed(14, g, n, r),
            [s["response_updates"]],
            lambda u, model: model.save(folder / "response_model.npz"),
            device=device,
        )
        model = Diffusion.load(folder / "response_model.npz", device)
        z = np.load(folder / "z.npz")
        arrays = {}
        for which in ("release", "diagnostic"):
            draw = model.generate(z[which], spec[which + "_xy_seed"])

            draw = draw @ a["factor"].T + a["location"]
            arrays[which] = np.column_stack((draw + a[which + "_mean"], z[which]))
        np.savez(folder / "conditional.npz", **arrays)
        losses = {}
        for j, (split, target, zvals) in enumerate(
            [("train", a["target"], train[:, k:]), ("test", a["held_target"], held[:, k:])]
        ):
            loss = model.losses(target, zvals, seed(seed(15, g, n, r), j), draws=2)
            losses[split + "_mse"] = float(loss.astype(float).mean())
        write(folder / "conditional_loss.json", losses)


def run_stage(stage, g, n, r):
    if r not in CPU_REPS:
        return run_gpu("conditional", stage, g, n, r)
    # The two replacement replications used the CPU for both diffusion stages.
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        generate(stage, g, n, r, device="cpu")
    finally:
        torch.use_deterministic_algorithms(previous)


def fit_case(g, n, r):
    key = case_key(g, n, r)
    config = settings("fit_settings")["groups"][f"g{g}_n{n}"]
    folder = logs("conditional") / key
    run_stage("z", g, n, r)
    with np.load(data_file(g, n, r)) as samples:
        train = samples["train"]
        held = np.vstack((samples["test"], samples["other"]))
    models, residual = fit_means(train, config["means"], seed(25, g, n, r))
    white = config["conditional"]["family"] == "white"
    loc = residual.mean(0) if white else np.zeros(3)
    center = residual - loc
    factor = np.linalg.cholesky(center.T @ center / n) if white else np.eye(3)
    held_residual = held[:, :3] - np.column_stack(
        [model.predict(held[:, 3:]) for model in models]
    )
    with np.load(folder / "z.npz") as z:
        predictions = {
            which + "_mean": np.column_stack([model.predict(z[which]) for model in models])
            for which in z.files
        }
    np.savez(
        folder / "response_inputs.npz",
        target=np.linalg.solve(factor, center.T).T,
        location=loc,
        factor=factor,
        held_target=np.linalg.solve(factor, (held_residual - loc).T).T,
        **predictions,
    )
    run_stage("response", g, n, r)
