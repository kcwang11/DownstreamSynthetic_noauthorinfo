"""Select spline intervals and slope bounds on the construction reserve."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("spline_search")
    raise SystemExit

from itertools import product

import numpy as np
from regressions.final_run.baseline.baseline import mean_fit
from regressions.final_run.splines.splines import fit
from run import VERIFY, archive, development, logs, read, settings, write
from run import ncseed as seed


def smoothness_bounds(values, parameters, seed):
    z = values[:, 3:]
    quantiles = np.quantile(z[:, :4], [0.25, 0.5, 0.75], axis=0)
    # Use observed rows for the other coordinates, preserving legal category
    # combinations while varying a continuous coordinate along each slice.
    base = z[[int(np.argmin(np.sum((z[:, :4] - q) ** 2, axis=1))) for q in quantiles]].copy()
    bounds = np.empty((3, 4))
    for target in range(3):
        model = mean_fit(z, values[:, target], parameters[target], seed + target)
        for axis in range(4):
            points = np.repeat(base, 31, axis=0)
            points[:, axis] = np.tile(np.linspace(0, 1, 31), 3)
            pred = model.predict(points).reshape(3, 31)
            bounds[target, axis] = max(1.0, 2 * float(np.abs(np.diff(pred, axis=1)).max()) * 30)
    ranges = np.maximum(np.max(np.abs(values[:, :3]), axis=0) * 2, 2.0)
    return bounds, ranges


def splines(g):
    k, dataset = 3, "nhanes"
    scores = {}
    for split in range(2):
        outer, valid = development(g, split)
        params = settings("fit_settings")["groups"][f"g{g}_n8000"]["nuisance"]
        bounds, _ = smoothness_bounds(outer, params, seed(1801, split))
        for j in range(k):
            for candidate, (K, multiplier) in enumerate(
                product([2, 4, 8], [0.5, 1.0, 2.0, 4.0])
            ):
                vector = np.asarray(bounds[j]) * multiplier
                config = dict(dataset=dataset, intervals=K, bounds=vector.tolist())
                try:
                    model = fit(outer[:, k:], outer[:, j], config)
                    mse = float(np.mean((model.predict(valid[:, k:]) - valid[:, j]) ** 2))
                except ValueError:
                    mse = None
                scores.setdefault((j, candidate), []).append(
                    dict(reserve=0, split=split, vector=vector.tolist(), mse=mse)
                )
    refs = read(archive("spline_search") / "spline.json")["global_choices"] if VERIFY else {}
    choices = []
    for j in range(k):
        eligible = [
            (float(np.mean([row["mse"] for row in rows])), c)
            for (col, c), rows in scores.items()
            if col == j and all(row["mse"] is not None for row in rows)
        ]
        score, c = min(eligible)
        vec = np.median([row["vector"] for row in scores[j, c]], axis=0)
        if VERIFY:
            ref = refs[f"{dataset}_o{max(0, g - 1)}_t{j}"]
            assert c == ref["candidate"]
            np.testing.assert_allclose(vec, ref["config"]["bounds"], rtol=1e-10)
        choices.append(dict(candidate=c, bounds=vec.tolist(), validation_mse=score))
    write(
        logs("spline_search") / f"spline_g{g}.json",
        dict(choices=choices, candidates={f"{j}/{c}": rows for (j, c), rows in scores.items()}),
    )
