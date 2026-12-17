"""Select GroupSort architecture, regularization and stopping rule using development samples."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("groupsort_search")
    raise SystemExit


import copy
import time

import numpy as np
import torch
from regressions.final_run.groupsort.groupsort import fit as final_fit
from regressions.final_run.groupsort.groupsort import predict as final_predict
from run import (
    VERIFY,
    archived,
    development,
    logs,
    ncseed,
    read,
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


def fit_first(
    z,
    y,
    config,
    random_seed,
    updates,
    device="cpu",
    stop=None,
    select_training=False,
    check_every=250,
):
    started = time.perf_counter()
    assert np.isfinite(z).all() and np.isfinite(y).all() and np.max(np.abs(y)) <= B
    net = Network(z.shape[1], config, random_seed).to(device)
    with torch.no_grad():
        net.layers[-1].bias.fill_(float(np.mean(y)) / config["L"])
    net.project()
    x = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
    target = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    # Dividing the loss by a positive fixed scale does not change its minimizer.
    loss_scale = max(float(np.std(y)), 0.1)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.get("lr", 0.003), weight_decay=0.0)
    rng = torch.Generator(device=device).manual_seed(int(random_seed) + 73)
    history, best_state, best_score, selected_update = [], None, float("inf"), 0

    def mse_on(z_eval, y_eval):
        # Chunked evaluation does not feed evaluation outcomes into optimization.
        prediction = predict(net, z_eval)
        return float(np.mean((prediction - y_eval) ** 2))

    for update in range(updates + 1):
        if update % check_every == 0 or update == updates:
            if stop is not None or select_training or update in (0, updates):
                train_mse = mse_on(z, y)
                stop_mse = mse_on(*stop) if stop is not None else None
                score = stop_mse if stop is not None else train_mse
                history.append(
                    dict(update=update, training_mse=train_mse, stopping_mse=stop_mse)
                )
                if score < best_score:
                    best_score, selected_update = score, update
                    best_state = copy.deepcopy(net.state_dict())
        if update == updates:
            break
        ix = torch.randint(
            len(x), (min(config.get("batch_size", 512), len(x)),), device=device, generator=rng
        )
        optimizer.zero_grad(set_to_none=True)
        loss = ((net(x[ix]) - target[ix]) / loss_scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite GroupSort loss")
        loss.backward()
        optimizer.step()
        net.project()
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    diagnostics = certificate(net)
    diagnostics.update(
        training_mse=mse_on(z, y),
        history=history,
        selected_update=selected_update,
        executed_updates=updates,
        seconds=time.perf_counter() - started,
        training_n=len(y),
        loss_scale=loss_scale,
        loss="unpenalized squared error",
        selection="inner stopping MSE" if stop is not None else "training MSE",
        response_B_violations=0,
    )
    return net, diagnostics


def fit_second(
    z,
    y,
    config,
    random_seed,
    updates,
    device="cpu",
    stop=None,
    select_training=False,
    check_every=250,
):
    started = time.perf_counter()
    assert np.isfinite(z).all() and np.isfinite(y).all() and np.max(np.abs(y)) <= B
    net = Network(z.shape[1], config, random_seed).to(device)
    with torch.no_grad():
        net.layers[-1].bias.fill_(float(np.mean(y)) / config["L"])
    net.project()
    x = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
    target = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    loss_scale = max(float(np.std(y)), 0.1)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    rng = torch.Generator(device=device).manual_seed(int(random_seed) + 73)
    history, best_state, best_score, selected_update = [], None, float("inf"), 0

    def mse_on(z_eval, y_eval):
        return float(np.mean((predict(net, z_eval) - y_eval) ** 2))

    for update in range(updates + 1):
        if update % check_every == 0 or update == updates:
            if stop is not None or select_training or update in (0, updates):
                train_mse = mse_on(z, y)
                stop_mse = mse_on(*stop) if stop is not None else None
                score = stop_mse if stop is not None else train_mse
                history.append(
                    dict(update=update, training_mse=train_mse, stopping_mse=stop_mse)
                )
                if score < best_score:
                    best_score, selected_update = score, update
                    best_state = copy.deepcopy(net.state_dict())
        if update == updates:
            break
        ix = torch.randint(
            len(x), (min(config.get("batch_size", 512), len(x)),), device=device, generator=rng
        )
        optimizer.zero_grad(set_to_none=True)
        loss = ((net(x[ix]) - target[ix]) / loss_scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite GroupSort loss")
        loss.backward()
        optimizer.step()
        net.project()
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    diagnostics = certificate(net)
    diagnostics.update(
        training_mse=mse_on(z, y),
        history=history,
        selected_update=selected_update,
        executed_updates=updates,
        seconds=time.perf_counter() - started,
        training_n=len(y),
        loss_scale=loss_scale,
        loss="squared error",
        optimizer="AdamW",
        weight_decay=config["weight_decay"],
        dropout=False,
        selection="inner stopping MSE" if stop is not None else "training MSE",
        response_B_violations=0,
    )
    return net, diagnostics


def groupsort(g):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    targets = ["bmi", "waist", "hdl"] if g == 1 else ["sbp"]
    k = 3
    outer, valid = development(g, 0)
    for name in targets:
        j = 2 if name == "sbp" else targets.index(name)
        width_depth = None
        for phase, training, archive in [
            (1, fit_first, "groupsort_architecture"),
            (2, fit_second, "groupsort_candidates"),
        ]:
            protocol = settings(archive + "_grid")
            grid = protocol["candidate_grid"]
            options = (
                list(range(len(grid))) if phase == 1 else protocol["candidates_by_target"][name]
            )
            if phase == 2:
                assert all((grid[c]["width"], grid[c]["depth"]) == width_depth for c in options)

            def fit(c, start, updates):
                net, log = training(
                    outer[:2400, k:],
                    outer[:2400, j],
                    grid[c],
                    ncseed(2810, start),
                    updates,
                    device="cpu",
                    stop=(outer[2400:, k:], outer[2400:, j]),
                )
                loss = float(np.mean((predict(net, valid[:, k:]) - valid[:, j]) ** 2))
                return dict(candidate=c, start=start, mse=loss, update=log["selected_update"])

            screen = sorted(
                [fit(c, 0, 1000) for c in options],
                key=lambda row: (row["mse"], row["candidate"]),
            )
            finalists = [row["candidate"] for row in screen[:3]]
            if phase == 2:
                for positive in (False, True):
                    finalists.append(
                        next(
                            row["candidate"]
                            for row in screen
                            if (grid[row["candidate"]]["weight_decay"] > 0) == positive
                        )
                    )
            final = [
                fit(c, s, 6000 if phase == 1 else 12000)
                for c in dict.fromkeys(finalists)
                for s in (0, 1)
            ]
            score, c = min(
                (np.mean([x["mse"] for x in final if x["candidate"] == c]), c)
                for c in set(finalists)
            )
            width_depth = (grid[c]["width"], grid[c]["depth"])
            updates = max(
                1000, int(np.median([x["update"] for x in final if x["candidate"] == c]))
            )
            if VERIFY:
                ref = archived("groupsort_search", archive, "selections_frozen.json")[
                    "choices"
                ][name]
                assert c == ref["candidate"] and updates == ref["frozen_updates"]
            write(
                logs("groupsort_search") / f"groupsort_{name}_stage{phase}.json",
                dict(candidate=c, updates=updates, screen=screen, final=final),
            )


def stopping(g):

    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    outer, valid = development(g, 0)
    cols = [("bmi", 0), ("waist", 1), ("hdl", 2)] if g == 1 else [("sbp", 2)]
    k = 3
    for target, j in cols:
        choice = read(logs("groupsort_search") / f"groupsort_{target}_stage2.json")
        grid = settings("groupsort_candidates_grid")["candidate_grid"]
        config = dict(grid[choice["candidate"]], batch_size=1024)
        fixed, auto = [], []
        for start in range(2):
            net, diagnostics = final_fit(
                outer[:2400, k:],
                outer[:2400, j],
                config,
                ncseed(2810, start),
                choice["updates"],
                validate=True,
            )
            fixed.append(float(np.mean((final_predict(net, valid[:, k:]) - valid[:, j]) ** 2)))
            net.load_state_dict(diagnostics["_auto_state"])
            auto.append(float(np.mean((final_predict(net, valid[:, k:]) - valid[:, j]) ** 2)))
        enabled = bool(
            np.mean(auto) <= 1.01 * np.mean(fixed)
            and all(a <= 1.03 * f for a, f in zip(auto, fixed))
        )
        write(
            logs("groupsort_search") / f"groupsort_{target}_stopping.json",
            dict(enabled=enabled, fixed=fixed, automatic=auto),
        )
        if VERIFY:
            ref = read(logs("groupsort_search") / "archive/groupsort_stopping.json")[
                "decisions"
            ][target]
            assert ref["enabled"] == enabled
            np.testing.assert_allclose(
                [np.mean(fixed), np.mean(auto)],
                [ref["fixed_budget_mse"], ref["automatic_mse"]],
                rtol=1e-9,
            )
