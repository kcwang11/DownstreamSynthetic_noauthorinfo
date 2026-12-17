"""Adjust the release using an independent pilot and the real-data estimate. No separate search is required."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("calibration")
    raise SystemExit


from regressions.final_run.baseline.baseline import coefficient
from run import write


def calibrated_coefficient(joint, matrix, params, pilot_seed, fold_seed, target, folder):
    pilot = coefficient(joint["pilot"], params, pilot_seed)[0]
    calibrated = matrix.copy()
    calibrated[:, 2] += calibrated[:, :2] @ (target - pilot)
    write(
        folder / "pilot.json",
        dict(
            target=target.tolist(), pilot=pilot.tolist(), adjustment=(target - pilot).tolist()
        ),
    )
    return coefficient(calibrated, params, fold_seed)[0]
