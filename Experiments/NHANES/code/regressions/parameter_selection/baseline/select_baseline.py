"""Select boosted regression settings for BMI, waist and each outcome."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("baseline_search")
    raise SystemExit

import json
import time

import numpy as np
from regressions.final_run.baseline.baseline import mean_fit
from run import VERIFY, archive, development, logs, read, settings, write
from run import ncseed as seed

MEANS = settings("baseline_grid")
RUN = logs("baseline_search")


def mean_task(exp, outcome):
    path = RUN / "tuning" / f"{exp}_{outcome}_means.json"
    if path.exists():
        return json.loads(path.read_text())
    start = time.time()
    rows = []
    for split_seed in [0, 1]:
        train, _ = development(outcome + 1, split_seed)
        for target in range(3):
            for index, config in enumerate(MEANS):
                model = mean_fit(
                    train[:2400, 3:],
                    train[:2400, target],
                    config,
                    seed(100, split_seed, target),
                )
                score = float(
                    np.mean((model.predict(train[2400:, 3:]) - train[2400:, target]) ** 2)
                )
                rows.append(
                    dict(
                        split_seed=split_seed,
                        target=target,
                        candidate=index,
                        validation_mse=score,
                    )
                )
    chosen = []
    for target in range(3):
        scores = [
            float(
                np.mean(
                    [
                        r["validation_mse"]
                        for r in rows
                        if r["target"] == target and r["candidate"] == i
                    ]
                )
            )
            for i in range(len(MEANS))
        ]
        chosen.append(int(np.argmin(scores)))
    result = dict(
        experiment=exp,
        outcome=outcome,
        objective="target_specific_validation_MSE",
        rows=rows,
        selected_indices=chosen,
        selected=[MEANS[i] for i in chosen],
        seconds=time.time() - start,
    )
    write(path, result)
    return result


def baseline(g):
    choice = mean_task("observed", g - 1)
    if VERIFY:
        assert (
            choice["selected"]
            == read(archive("joint_search") / f"nhanes_original_{g - 1}.json")["means"]
        )
    return choice
