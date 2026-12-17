"""Cross-fit the three conditional means and estimate the BMI and waist coefficients."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("baseline")
    raise SystemExit

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def mean_fit(z, target, config, seed):
    return HistGradientBoostingRegressor(
        **config, early_stopping=False, random_state=int(seed)
    ).fit(z, target)


def oof_means(values, parameters, seed, folds=5, full=False):
    z, targets = values[:, 3:], values[:, :3]
    pred = np.empty_like(targets)
    for fold, (fit, valid) in enumerate(
        KFold(folds, shuffle=True, random_state=int(seed)).split(z)
    ):
        for j in range(3):
            model = mean_fit(z[fit], targets[fit, j], parameters[j], seed + fold * 7 + j)
            pred[valid, j] = model.predict(z[valid])
    fitted = (
        [mean_fit(z, targets[:, j], parameters[j], seed + j + 97) for j in range(3)]
        if full
        else None
    )
    return pred, fitted


def coefficient(values, parameters, seed, prediction=None):
    prediction = oof_means(values, parameters, seed)[0] if prediction is None else prediction
    residual = values[:, :3] - prediction
    gram = residual[:, :2].T @ residual[:, :2] / len(values)
    eigenvalues = np.linalg.eigvalsh(gram)
    condition = float(eigenvalues[-1] / eigenvalues[0])
    if eigenvalues[0] <= 1e-9 or condition > 1e10:
        raise ValueError(f"Ill-conditioned residual covariance: {eigenvalues}")
    beta = np.linalg.solve(gram, residual[:, :2].T @ residual[:, 2] / len(values))
    return beta, {"gram_min_eigenvalue": float(eigenvalues[0]), "gram_condition": condition}
