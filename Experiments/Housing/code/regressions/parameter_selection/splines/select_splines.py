"""Select spline resolution and slope bounds by prediction error on held-out records."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("spline_search")
    raise SystemExit

from dataclasses import dataclass
from itertools import product

import numpy as np
from regressions.final_run.baseline.baseline import (
    PRIMARY_NUISANCE_SETTINGS,
    NuisanceSettings,
    make_nuisance_learner,
)
from regressions.final_run.splines.splines import fit

from data.prepare import TabularSample
from run import VERIFY, archive, development, logs, ncseed, read, write


@dataclass(frozen=True)
class SmoothnessGridSettings:
    grid_points: int = 31
    representative_quantiles: tuple[float, ...] = (0.25, 0.5, 0.75)
    inflation_factor: float = 2.0


@dataclass(frozen=True)
class SmoothnessBounds:
    x: np.ndarray
    y: np.ndarray
    grid_settings: SmoothnessGridSettings


def estimate_owner_smoothness_bounds(
    real_sample: TabularSample,
    nuisance_settings: NuisanceSettings,
    random_seed: int,
    grid_settings: SmoothnessGridSettings = SmoothnessGridSettings(),
) -> SmoothnessBounds:
    real_sample.validate()
    models = []
    for offset, response in enumerate((real_sample.x, real_sample.y)):
        model = make_nuisance_learner(
            "hist_gradient_boosting", nuisance_settings, random_seed + offset
        )
        model.fit(real_sample.z, response)
        models.append(model)
    grid = np.linspace(0.0, 1.0, grid_settings.grid_points)
    quantiles = np.quantile(real_sample.z, grid_settings.representative_quantiles, axis=0)

    def bounds_for(model) -> np.ndarray:
        output = np.zeros(3, dtype=float)
        for axis in range(3):
            other = [value for value in range(3) if value != axis]
            largest = 0.0
            for first in range(len(grid_settings.representative_quantiles)):
                for second in range(len(grid_settings.representative_quantiles)):
                    points = np.empty((grid.size, 3), dtype=float)
                    points[:, axis] = grid
                    points[:, other[0]] = quantiles[first, other[0]]
                    points[:, other[1]] = quantiles[second, other[1]]
                    predictions = model.predict(points)
                    largest = max(
                        largest, float(np.max(np.abs(np.diff(predictions) / np.diff(grid))))
                    )
            output[axis] = grid_settings.inflation_factor * largest
        return output

    return SmoothnessBounds(bounds_for(models[0]), bounds_for(models[1]), grid_settings)


def splines(g):
    k, dataset = 2, "housing"
    scores = {}
    for reserve, split in product(range(1 if g else 3), range(2)):
        outer, valid = development(g, reserve, split)
        b = estimate_owner_smoothness_bounds(
            TabularSample.from_matrix_xy_z(outer), PRIMARY_NUISANCE_SETTINGS, ncseed(1800, split)
        )
        bounds = [b.x, b.y]
        for j in range(k):
            for candidate, (K, multiplier) in enumerate(product([2, 4, 8], [0.5, 1.0, 2.0, 4.0])):
                vector = np.asarray(bounds[j]) * multiplier
                config = dict(dataset=dataset, intervals=K, bounds=vector.tolist())
                try:
                    model = fit(outer[:, k:], outer[:, j], config)
                    mse = float(np.mean((model.predict(valid[:, k:]) - valid[:, j]) ** 2))
                except ValueError:
                    mse = None
                scores.setdefault((j, candidate), []).append(
                    dict(reserve=reserve, split=split, vector=vector.tolist(), mse=mse)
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
