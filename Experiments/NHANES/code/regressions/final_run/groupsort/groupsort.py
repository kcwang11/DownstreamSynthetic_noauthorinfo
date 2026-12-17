"""Fit constrained GroupSort networks with the original per-case device choices."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("groupsort")
    raise SystemExit


import numpy as np
import torch
from run import (
    case_key,
    logs,
    ncseed,
    read,
    run_gpu,
    settings,
    write,
)
from torch import nn

B = 40.0
MARGIN = 1.0 - 2e-6


class GroupSort(nn.Module):
    def forward(self, x):
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        first, second = pairs[..., 0], pairs[..., 1]
        return torch.stack(
            (torch.minimum(first, second), torch.maximum(first, second)), -1
        ).flatten(-2)


class Network(nn.Module):
    def __init__(self, inputs, config, random_seed):
        super().__init__()
        assert config["width"] % 2 == 0
        self.config = dict(config)
        self.budget = max(config["depth"], config["width"] // 2, 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(random_seed))
            sizes = [inputs] + [config["width"]] * config["depth"] + [1]
            self.layers = nn.ModuleList(
                [nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
            )
            for layer in self.layers:
                nn.init.zeros_(layer.bias)
        self.activation = GroupSort()
        self.project()

    @torch.no_grad()
    def project(self):
        for index, layer in enumerate(self.layers):
            norms = torch.linalg.vector_norm(
                layer.weight, ord=2 if index == 0 else 1, dim=1, keepdim=True
            )
            layer.weight.mul_((MARGIN / norms.clamp_min(1e-30)).clamp(max=1))
            layer.bias.clamp_(-self.budget, self.budget)

    def forward(self, z):
        # Fixed nonexpansive extension from the corollary's covariate cube.
        x = z.clamp(0, 1)
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return (self.config["L"] * self.layers[-1](x).squeeze(-1)).clamp(-2 * B, 2 * B)


@torch.no_grad()
def certificate(net):
    norms = [
        float(
            torch.linalg.vector_norm(
                layer.weight.detach().double(), ord=2 if j == 0 else 1, dim=1
            )
            .max()
            .cpu()
        )
        for j, layer in enumerate(net.layers)
    ]
    bias = max(float(layer.bias.detach().abs().max().cpu()) for layer in net.layers)
    assert all(v <= 1 + 1e-7 for v in norms), norms
    assert bias <= net.budget + 1e-7, (bias, net.budget)
    assert net.config["depth"] <= net.budget and net.config["width"] <= 2 * net.budget
    return dict(
        row_norms=norms,
        first_row_norm="euclidean",
        subsequent_row_norm="absolute_sum",
        certified_lipschitz=net.config["L"] * float(np.prod(norms)),
        L=net.config["L"],
        bias_max=bias,
        bias_cap=net.budget,
        depth=net.config["depth"],
        width=net.config["width"],
        K=net.budget,
        prediction_bound=2 * B,
        input_clipping="coordinatewise [0,1]",
        global_optimization_gap_certified=False,
    )


@torch.no_grad()
def predict(net, z, batch_size=8192):
    device = next(net.parameters()).device
    out = []
    for first in range(0, len(z), batch_size):
        x = torch.as_tensor(
            np.asarray(z[first : first + batch_size]), dtype=torch.float32, device=device
        )
        out.append(net(x).cpu().numpy())
    result = np.concatenate(out)
    assert np.isfinite(result).all() and np.max(np.abs(result)) <= 2 * B + 1e-5
    return result


import copy
import time

from sklearn.model_selection import KFold

STOP_RULE = dict(
    min_updates=2000, patience_updates=1500, improvement_variance_fraction=1e-4, check_every=250
)


def fit(z, y, config, random_seed, updates, device="cpu", automatic=False, validate=False):
    before = time.perf_counter()
    assert np.isfinite(z).all() and np.isfinite(y).all() and np.max(np.abs(y)) <= B
    net = Network(z.shape[1], config, random_seed).to(device)
    with torch.no_grad():
        net.layers[-1].bias.fill_(float(np.mean(y)) / config["L"])
    net.project()
    x = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
    target = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    scale = max(float(np.std(y)), 0.1)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    rng = torch.Generator(device=device).manual_seed(int(random_seed) + 73)
    best_mse, best_update, best_state = float("inf"), 0, None
    significant_mse, last_improvement = float("inf"), 0
    threshold = max(1e-8, STOP_RULE["improvement_variance_fraction"] * float(np.var(y)))
    auto_state, auto_update, auto_executed = None, None, None
    history = []
    for update in range(updates + 1):
        if update % STOP_RULE["check_every"] == 0 or update == updates:
            mse = float(np.mean((predict(net, z) - y) ** 2))
            history.append(dict(update=update, training_mse=mse))
            if mse < best_mse:
                best_mse, best_update, best_state = mse, update, copy.deepcopy(net.state_dict())
            if mse < significant_mse - threshold:
                significant_mse, last_improvement = mse, update
            stopped = (
                update >= STOP_RULE["min_updates"]
                and update - last_improvement >= STOP_RULE["patience_updates"]
            )
            if stopped and auto_state is None:
                auto_state, auto_update, auto_executed = (
                    copy.deepcopy(best_state),
                    best_update,
                    update,
                )
            if stopped and automatic:
                break
        if update == updates:
            break
        ix = torch.randint(len(x), (config["batch_size"],), device=device, generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = ((net(x[ix]) - target[ix]) / scale).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite GroupSort loss")
        loss.backward()
        optimizer.step()
        net.project()
    net.load_state_dict(best_state)
    net.eval()
    diagnostics = certificate(net)
    diagnostics.update(
        training_mse=best_mse,
        selected_update=best_update,
        executed_updates=update,
        max_updates=updates,
        automatic_stopping=automatic,
        history=history,
        seconds=time.perf_counter() - before,
        optimizer="AdamW",
        batch_size=config["batch_size"],
        gradient_clip_norm=None,
        linear_then_nn=False,
    )
    if validate:
        diagnostics["_auto_state"] = auto_state if auto_state is not None else best_state
        diagnostics["auto_selected_update"] = (
            auto_update if auto_update is not None else best_update
        )
        diagnostics["auto_executed_updates"] = (
            auto_executed if auto_executed is not None else update
        )
    return net, diagnostics


def groupsort(g, n, r, device):
    folder = logs("groupsort") / case_key(g, n, r)
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    matrix = np.load(logs("joint") / case_key(g, n, r) / "joint.npz")["release"]
    targets = ["bmi", "waist", "hdl" if g == 1 else "sbp"]
    choices = settings("fit_settings")["groupsort"]
    fold_seed = ncseed(311, r, n, 20 * n)
    k = len(targets)
    case = settings("fit_seeds")[case_key(g, n, r)]["case"]
    overrides = settings("fit_settings")["mixed_devices"].get(case, {})
    predictions = {}
    records = []
    for fold, (train, test) in enumerate(
        KFold(5, shuffle=True, random_state=fold_seed).split(matrix)
    ):
        for j, target in enumerate(targets):
            choice = choices[target]
            for start in range(2):
                if overrides.get(f"{fold}/{j}/{start}", device) != device:
                    continue
                fit_seed = ncseed(2820, fold_seed, fold, j, start)
                model, log = fit(
                    matrix[train, k:],
                    matrix[train, j],
                    choice["config"],
                    fit_seed,
                    choice["frozen_updates"],
                    device=device,
                    automatic=choice["automatic"],
                )
                label = f"f{fold}_t{j}_s{start}"
                predictions[label] = predict(model, matrix[test, k:])
                records.append(
                    dict(
                        label=label,
                        fold=fold,
                        column=j,
                        target=target,
                        start=start,
                        seed=fit_seed,
                        training_mse=log["training_mse"],
                        update=log["selected_update"],
                    )
                )
    np.savez(folder / f"groupsort_{device}.npz", **predictions)
    write(folder / f"groupsort_{device}_fits.json", records)


def fit_groupsort(g, n, r, fold_seed, matrix):
    k = 3
    folder = logs("groupsort") / case_key(g, n, r)
    recorded = settings("fit_seeds")[case_key(g, n, r)]
    overrides = settings("fit_settings")["mixed_devices"].get(recorded["case"])
    devices = sorted(set(overrides.values())) if overrides else [recorded["backend"]]
    predictions = np.empty((len(matrix), k))
    records = []
    outputs = {}
    for device in devices:
        if device == "cuda":
            run_gpu("groupsort", "cuda", g, n, r)
        else:
            groupsort(g, n, r, "cpu")
        with np.load(folder / f"groupsort_{device}.npz") as values:
            outputs.update({label: values[label] for label in values})
        records.extend(read(folder / f"groupsort_{device}_fits.json"))
    for fold, (_, test) in enumerate(
        KFold(5, shuffle=True, random_state=fold_seed).split(matrix)
    ):
        for column in range(k):
            options = [
                row for row in records if row["fold"] == fold and row["column"] == column
            ]
            if len(options) != 2:
                raise ValueError(
                    f"Expected two starts for {case_key(g, n, r)}, fold {fold}, column {column}"
                )
            best = min(options, key=lambda row: (row["training_mse"], row["start"]))
            predictions[test, column] = outputs[best["label"]]
    return predictions
