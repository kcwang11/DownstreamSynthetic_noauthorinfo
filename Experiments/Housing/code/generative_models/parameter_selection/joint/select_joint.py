"""Compare joint DDPM widths and update counts on held-out Housing records."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("joint_search")
    raise SystemExit

import numpy as np

from data.prepare import TabularSample, load_california_housing_split
from run import VERIFY, archived, write


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


from functools import partial

from generative_models.final_run.joint.joint import (
    DdpmSettings,
    _FiveDimensionalDenoiser,
    fit_ddpm_generator,
)
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

BASE = 2026102801
NS = (500, 2000, 8000)
REPS = 3
CANDIDATES = (("original", 128, 5000), ("longer", 128, 20000), ("wider_longer", 256, 20000))


def seed(*parts):
    return _seed(BASE, *parts)


def subset(sample, indices):
    return TabularSample(
        sample.x[indices], sample.y[indices], sample.z[indices], np.asarray(indices)
    )


class PilotDenoiser(_FiveDimensionalDenoiser):
    def __init__(self, settings, width):
        super().__init__(settings)
        layers = []
        input_width = 5 + settings.time_embedding_dimension
        for _ in range(3):
            layers.extend((nn.Linear(input_width, width), nn.SiLU()))
            input_width = width
        layers.append(nn.Linear(width, 5))
        self.network = nn.Sequential(*layers)


def reference_draw(sample, rep, draw, stage, offset=0):
    # Same records for every candidate and n; paired across comparisons.
    indices = np.random.default_rng(seed(rep, draw, stage)).permutation(sample.x.size)
    return subset(sample, indices[offset : offset + 500])


def fidelity(generator, reference, rep, stage, draws):
    values = []
    baselines = []
    for draw in range(draws):
        real = reference_draw(reference, rep, draw, stage)
        second = reference_draw(reference, rep, draw, stage, 500)
        synthetic = generator.generate(500, seed(rep, draw, stage, 1))
        values.append(exact_equal_weight_empirical_w1(real, synthetic))
        baselines.append(exact_equal_weight_empirical_w1(real, second))
    return dict(
        w1=float(np.mean(values)),
        real_real_w1=float(np.mean(baselines)),
        w1_excess=float(np.mean(np.array(values) - baselines)),
        draws=draws,
        w1_values=values,
    )


def california_ground_cost(first: TabularSample, second: TabularSample) -> np.ndarray:
    """Return |X-X'| + |Y-Y'| + ||Z-Z'||_2 with normalized Z."""

    first.validate()
    second.validate()
    return (
        np.abs(first.x[:, None] - second.x[None, :])
        + np.abs(first.y[:, None] - second.y[None, :])
        + cdist(first.z, second.z, metric="euclidean")
    )


def exact_equal_weight_empirical_w1(first: TabularSample, second: TabularSample) -> float:
    """Minimum-cost one-to-one assignment, reported as mean matched cost."""

    if first.x.size != second.x.size:
        raise ValueError("empirical measures must have the same number of records")
    cost = california_ground_cost(first, second)
    rows, columns = linear_sum_assignment(cost)
    return float(np.mean(cost[rows, columns]))


def joint_pilot(folder):

    full = load_california_housing_split().full
    ordering = np.random.default_rng(seed(1)).permutation(full.x.size)
    development = subset(full, ordering[5000:7000])
    scores = {}
    for name, width, updates in CANDIDATES:
        rows = []
        for n in NS:
            for rep in range(REPS):
                order = np.random.default_rng(seed(rep, 3)).permutation(ordering[7000:])
                train = subset(full, order[:n])
                settings = DdpmSettings(
                    device="cuda", optimization_updates=updates, float32_matmul_precision="high"
                )
                factory = None if width == 128 else partial(PilotDenoiser, width=width)
                generator = fit_ddpm_generator(
                    train, seed(n, rep, 6), settings, denoiser_factory=factory
                )
                metrics = fidelity(generator, development, rep, 10, 3)
                write(folder / f"{name}_n{n}_r{rep}.json", metrics)
                rows.append(metrics["w1"])
        scores[name] = float(np.mean(rows))
    selected = min(scores, key=scores.get)
    write(folder / "selection.json", dict(selected=selected, scores=scores))
    if VERIFY:
        ref = archived("joint_search", "housing_joint", "selection.json")
        assert selected == ref["selected"]
        np.testing.assert_allclose(
            [scores[k] for k in scores], [ref["scores"][k] for k in scores], rtol=1e-8
        )
