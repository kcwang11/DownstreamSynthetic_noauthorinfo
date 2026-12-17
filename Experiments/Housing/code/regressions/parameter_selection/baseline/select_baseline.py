"""Compare boosted trees and neural regressions on observed and semisynthetic pilot samples."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("baseline_search")
    raise SystemExit

import numpy as np

from data.prepare import TabularSample, load_california_housing_split
from run import SPLITS, VERIFY, archived, logs, write


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


import copy
import json
import time
from dataclasses import dataclass

import torch
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

BETA0 = 0.25
WORK = logs("baseline_search")


@dataclass
class BoostedMeans:
    models: list

    def predict(self, z):
        return np.column_stack([model.predict(z) for model in self.models])


@dataclass
class NeuralMeans:
    model: object
    z_location: np.ndarray
    z_scale: np.ndarray
    y_location: np.ndarray
    y_scale: np.ndarray
    selected_updates: int
    validation_mse: float

    @torch.no_grad()
    def predict(self, z):
        data = torch.as_tensor(
            (z - self.z_location) / self.z_scale, dtype=torch.float32, device="cuda"
        )
        return self.model(data).cpu().numpy() * self.y_scale + self.y_location


def subset(sample, indices):
    return TabularSample(sample.x[indices], sample.y[indices], sample.z[indices])


def features(z, centers):
    terms = [z]
    terms.append(np.column_stack([z[:, i] * z[:, j] for i in range(3) for j in range(i, 3)]))
    distance = np.sum((z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    for width in (0.08, 0.25):
        terms.append(np.exp(-distance / (2 * width**2)))
    return np.column_stack(terms)


@dataclass
class FrozenPopulation:
    z_support: np.ndarray
    centers: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray

    def functions(self, z):
        predictions = features(np.asarray(z), self.centers) @ self.coefficients.T + self.intercept
        return predictions[:, 0], predictions[:, 1]

    def generate(self, size, seed):
        rng = np.random.default_rng(seed)
        z = self.z_support[rng.integers(len(self.z_support), size=size)].copy()
        f, g = self.functions(z)
        x = f + rng.uniform(-1.5, 1.5, size)
        y = BETA0 * x + g + rng.uniform(-0.75, 0.75, size)
        return TabularSample(x, y, z)


def population():
    full = load_california_housing_split().full
    order = np.random.default_rng(_seed(2026103201, 1)).permutation(len(full.x))
    construction = order[:4000]
    support = order[4000:]
    centers = (
        KMeans(n_clusters=24, n_init=10, random_state=_seed(2026103201, 2))
        .fit(full.z[construction])
        .cluster_centers_
    )
    design = features(full.z[construction], centers)
    fit = Ridge(alpha=1.0).fit(
        design,
        np.column_stack(
            (full.x[construction], full.y[construction] - BETA0 * full.x[construction])
        ),
    )
    pop = FrozenPopulation(full.z[support].copy(), centers, fit.coef_, fit.intercept_)
    return pop


BASE = 2026102812
GB = []
for i, (leaves, leaf, l2, lr, updates) in enumerate(
    (
        (7, 100, 10, 0.03, 2000),
        (15, 50, 10, 0.03, 2000),
        (31, 50, 10, 0.03, 2000),
        (31, 20, 1, 0.03, 3000),
        (63, 20, 10, 0.03, 2000),
        (15, 20, 1, 0.01, 4000),
        (7, 20, 0.1, 0.05, 3000),
        (31, 100, 100, 0.05, 2000),
    )
):
    GB.append(
        dict(
            name=f"hgb_{i}",
            family="gb",
            kind="hist",
            max_leaf_nodes=leaves,
            min_samples_leaf=leaf,
            l2_regularization=l2,
            learning_rate=lr,
            max_iter=updates,
        )
    )
for i, (depth, trees, lr, leaf) in enumerate(
    ((2, 1500, 0.03, 20), (3, 1500, 0.03, 20), (4, 1500, 0.03, 20), (3, 2500, 0.01, 40))
):
    GB.append(
        dict(
            name=f"gbr_{i}",
            family="gb",
            kind="classic",
            max_depth=depth,
            n_estimators=trees,
            learning_rate=lr,
            min_samples_leaf=leaf,
            subsample=0.8,
        )
    )
NN = []
for i, (width, layers, activation, wd, lr) in enumerate(
    (
        (64, 2, "tanh", 0.0001, 0.001),
        (128, 2, "tanh", 0.001, 0.001),
        (128, 2, "silu", 0.0001, 0.001),
        (128, 3, "silu", 0.001, 0.001),
        (128, 3, "relu", 0.001, 0.001),
        (256, 2, "silu", 0.001, 0.003),
        (256, 3, "silu", 0.01, 0.001),
        (128, 3, "tanh", 0.01, 0.001),
    )
):
    NN.append(
        dict(
            name=f"mlp_{i}",
            family="nn",
            width=width,
            layers=layers,
            activation=activation,
            weight_decay=wd,
            lr=lr,
            max_updates=12000,
            batch_size=512,
            ema=0.995,
        )
    )


def seed(*parts):
    return _seed(BASE, *parts)


def mse(pred, target):
    return np.mean((pred - target) ** 2, axis=0)


def build_network(config, fit_seed):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(fit_seed)
        layers = []
        width = 3
        activation = {"silu": nn.SiLU, "tanh": nn.Tanh, "relu": nn.ReLU}[config["activation"]]
        for _ in range(config["layers"]):
            layers.extend((nn.Linear(width, config["width"]), activation()))
            width = config["width"]
        layers.append(nn.Linear(width, 2))
        return nn.Sequential(*layers).cuda()


@dataclass
class NeuralEnsemble:
    models: list

    def predict(self, z):
        return np.mean([model.predict(z) for model in self.models], axis=0)


def fit_neural(z, y, config, fit_seed, validation=None, steps=None, schedule_steps=None):
    locz = z.mean(0)
    sdz = z.std(0)
    locy = y.mean(0)
    sdy = y.std(0)
    x = torch.tensor((z - locz) / sdz, device="cuda", dtype=torch.float32)
    target = torch.tensor((y - locy) / sdy, device="cuda", dtype=torch.float32)
    if validation is not None:
        vz, vy = validation
        vx = torch.tensor((vz - locz) / sdz, device="cuda", dtype=torch.float32)
        vt = torch.tensor((vy - locy) / sdy, device="cuda", dtype=torch.float32)
    model = build_network(config, fit_seed)
    averaged = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    rng = torch.Generator(device="cuda").manual_seed(fit_seed)
    updates = steps or config["max_updates"]
    schedule = schedule_steps or config["max_updates"]
    best = float("inf")
    best_step = updates
    best_state = None
    curve = []
    for update in range(1, updates + 1):
        chosen = torch.randint(len(z), (config["batch_size"],), generator=rng, device="cuda")
        multiplier = 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(update, schedule) / schedule))
        for group in opt.param_groups:
            group["lr"] = config["lr"] * multiplier
        opt.zero_grad(set_to_none=True)
        loss = ((model(x[chosen]) - target[chosen]) ** 2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            decay = min(config["ema"], (1 + update) / (10 + update))
            torch._foreach_mul_(list(averaged.parameters()), decay)
            torch._foreach_add_(
                list(averaged.parameters()), list(model.parameters()), alpha=1 - decay
            )
        if validation is not None and (update % 500 == 0 or update == updates):
            with torch.no_grad():
                per_target = ((averaged(vx) - vt) ** 2).mean(0).cpu().numpy()
            score = float(per_target.mean())
            assert np.isfinite(score)
            curve.append(
                dict(
                    update=update,
                    standardized_mse_x=float(per_target[0]),
                    standardized_mse_y=float(per_target[1]),
                )
            )
            if score < best:
                best = score
                best_step = update
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in averaged.state_dict().items()
                }
    if validation is not None:
        averaged.load_state_dict(best_state)
    fitted = NeuralMeans(
        averaged.eval(), locz, sdz, locy, sdy, best_step, best if validation is not None else 0.0
    )
    return fitted, curve


def fit_boost(z, y, config, fit_seed):
    params = {key: value for key, value in config.items() if key not in ("name", "family", "kind")}
    cls = HistGradientBoostingRegressor if config["kind"] == "hist" else GradientBoostingRegressor
    if config["kind"] == "hist":
        params["early_stopping"] = False
    return BoostedMeans(
        [cls(**params, random_state=fit_seed + j).fit(z, y[:, j]) for j in range(2)]
    )


def validate_case(train, config, experiment, split):
    exp_i = 0 if experiment == "observed" else 1
    path = WORK / "validation" / f"{experiment}_{config['name']}_split{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    order = np.random.default_rng(seed(exp_i, split, 1)).permutation(8000)
    a, v = order[:6400], order[6400:]
    targets = np.column_stack((train.x, train.y))
    fit_seed = seed(exp_i, split, 2)
    start = time.perf_counter()
    if config["family"] == "nn":
        fitted, curve = fit_neural(
            train.z[a], targets[a], config, fit_seed, (train.z[v], targets[v])
        )
    else:
        fitted = fit_boost(train.z[a], targets[a], config, fit_seed)
        curve = []
    errors = mse(fitted.predict(train.z[v]), targets[v])
    variance = targets[a].var(0)
    row = dict(
        experiment=experiment,
        name=config["name"],
        family=config["family"],
        split=split,
        mse_x=float(errors[0]),
        mse_y=float(errors[1]),
        standardized_mse_x=float(errors[0] / variance[0]),
        standardized_mse_y=float(errors[1] / variance[1]),
        selected_updates=fitted.selected_updates if config["family"] == "nn" else None,
        seconds=time.perf_counter() - start,
        curve=curve,
    )
    write(path, row)
    print(
        json.dumps(
            dict(
                event="validation_complete",
                **{key: value for key, value in row.items() if key != "curve"},
            )
        ),
        flush=True,
    )
    del fitted
    return row


def score(rows, name):
    rr = [r for r in rows if r["name"] == name]
    return float(np.mean([r["standardized_mse_x"] + r["standardized_mse_y"] for r in rr]) / 2)


def regression_pilot(folder):
    (folder / "validation").mkdir(parents=True, exist_ok=True)
    full = load_california_housing_split().full
    train = {
        "observed": subset(full, np.load(SPLITS / "housing_regression_pilot_rows.npy")),
        "semisynthetic": population().generate(8000, _seed(2026103201, 0, 20)),
    }
    grid = GB + NN
    rows = [
        validate_case(sample, c, experiment, 0)
        for experiment, sample in train.items()
        for c in grid
    ]
    shortlist = {
        family: sorted(
            (c["name"] for c in grid if c["family"] == family), key=lambda name: score(rows, name)
        )[:2]
        for family in ("gb", "nn")
    }
    for experiment, sample in train.items():
        for names in shortlist.values():
            for name in names:
                config = next(c for c in grid if c["name"] == name)
                rows.append(validate_case(sample, config, experiment, 1))
    chosen = {
        family: min(names, key=lambda name: score(rows, name))
        for family, names in shortlist.items()
    }
    scores = {name: score(rows, name) for names in shortlist.values() for name in names}
    steps = int(
        1.25 * np.median([r["selected_updates"] for r in rows if r["name"] == chosen["nn"]])
    )
    write(folder / "selection.json", dict(chosen=chosen, scores=scores, neural_refit_updates=steps))
    if VERIFY:
        ref = archived("baseline_search", "housing_regression", "selection.json")
        assert chosen == {k: v["name"] for k, v in ref["configurations"].items()}
        assert steps == ref["neural_refit_updates"]
        np.testing.assert_allclose(
            [scores[k] for k in scores], [ref["scores"][k] for k in scores], rtol=1e-8
        )
