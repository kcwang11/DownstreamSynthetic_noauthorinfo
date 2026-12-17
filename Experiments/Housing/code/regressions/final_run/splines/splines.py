"""Fit constrained splines on each fold of the joint synthetic sample."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("splines")
    raise SystemExit

import itertools

import numpy as np
from scipy import sparse

from run import ncseed


def tensor_hat_basis(z: np.ndarray, intervals: int) -> sparse.csr_matrix:
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != 3:
        raise ValueError("z must have three columns")
    clipped = np.clip(z, 0.0, 1.0)
    scaled = clipped * intervals
    lower = np.minimum(np.floor(scaled).astype(int), intervals - 1)
    fraction = scaled - lower
    side = intervals + 1
    bits = np.asarray(tuple(itertools.product((0, 1), repeat=3)), dtype=int)
    coordinates = lower[:, None, :] + bits[None, :, :]
    component_weights = np.where(
        bits[None, :, :] == 1,
        fraction[:, None, :],
        1.0 - fraction[:, None, :],
    )
    values = np.prod(component_weights, axis=2).ravel()
    columns = (
        (coordinates[:, :, 0] * side + coordinates[:, :, 1]) * side + coordinates[:, :, 2]
    ).ravel()
    rows = np.repeat(np.arange(z.shape[0]), 8)
    return sparse.csr_matrix(
        (values, (rows, columns)),
        shape=(z.shape[0], side**3),
    )


def adjacent_difference_matrix(intervals: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return D and axis labels with rows theta[next]-theta[current]."""

    side = intervals + 1
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    axes: list[int] = []
    row = 0
    for axis in range(3):
        for i in range(side):
            for j in range(side):
                for k in range(side):
                    coordinate = [i, j, k]
                    if coordinate[axis] == intervals:
                        continue
                    next_coordinate = coordinate.copy()
                    next_coordinate[axis] += 1
                    current_index = (coordinate[0] * side + coordinate[1]) * side + coordinate[2]
                    next_index = (
                        next_coordinate[0] * side + next_coordinate[1]
                    ) * side + next_coordinate[2]
                    rows.extend((row, row))
                    columns.extend((current_index, next_index))
                    values.extend((-1.0, 1.0))
                    axes.append(axis)
                    row += 1
    return (
        sparse.csr_matrix((values, (rows, columns)), shape=(row, side**3)),
        np.asarray(axes, dtype=int),
    )


import torch
from regressions.final_run.baseline.baseline import coefficient
from scipy.sparse.linalg import factorized
from sklearn.model_selection import KFold


class Regression:
    def __init__(self, config, coef, diagnostics):
        self.config = config
        self.coef = coef
        self.diagnostics = diagnostics

    def predict(self, z):
        return np.asarray(basis(z, self.config)[0] @ self.coef).ravel()

    def __call__(self, z):
        return torch.tensor(self.predict(z.numpy()), dtype=torch.float32)


def basis(z, config):
    k = config["intervals"]
    difference, axes = adjacent_difference_matrix(k)
    return tensor_hat_basis(z, k), difference, axes


def fit(z, y, config, max_iterations=10000, certify=True):
    design, difference, axes = basis(z, config)
    dimension = design.shape[1]
    slope = np.asarray(config["bounds"])[axes] / config["intervals"]
    coefficient_bound = 40.0
    constraint = sparse.vstack((difference, sparse.eye(dimension)), format="csr")
    limits = np.r_[slope, np.full(dimension, coefficient_bound)]
    gram = (design.T @ design / len(z) + 1e-6 * sparse.eye(dimension)).tocsc()
    rhs = np.asarray(design.T @ y).ravel() / len(z)
    ct = constraint.T.tocsr()
    ctc = (ct @ constraint).tocsc()
    rho = 0.05
    solve = factorized(gram + rho * ctc)
    coef = np.zeros(dimension)
    projected = np.zeros(len(limits))
    dual = projected.copy()
    converged = False
    for iteration in range(max_iterations):
        coef = solve(rhs + rho * (ct @ (projected - dual)))
        value = constraint @ coef
        previous = projected.copy()
        projected = np.clip(value + dual, -limits, limits)
        dual += value - projected
        primal = float(np.max(np.abs(value - projected)))
        dual_residual = float(np.max(np.abs(rho * (ct @ (projected - previous)))))
        if primal < 1e-5 and dual_residual < 1e-5:
            converged = True
            break
        if (iteration + 1) % 25 == 0:
            old = rho
            if dual_residual > 10 * max(primal, 1e-12):
                rho = max(rho / 2, 1e-6)
            elif primal > 10 * max(dual_residual, 1e-12):
                rho = min(rho * 2, 10.0)
            if old != rho:
                dual *= old / rho
                solve = factorized(gram + rho * ctc)
    violation = float(np.maximum(np.abs(constraint @ coef) - limits, 0).max())
    if certify and (not converged or violation > 2e-5):
        raise ValueError(f"Spline convergence/constraint failure: {iteration + 1},{violation}")
    diagnostics = dict(
        iterations=iteration + 1,
        converged=converged,
        max_constraint_violation=violation,
        target_location=0.0,
        target_scale=1.0,
        dimension=dimension,
        ridge=1e-6,
        prediction_bound=40.0,
        bounds=config["bounds"],
    )
    return Regression(config, coef, diagnostics)


def fit_fold(z, y, config, random_seed):
    fitted = fit(z, y, config, max_iterations=100_000, certify=True)
    return fitted, fitted.diagnostics


def spline_coefficient(matrix, fold_seed, config):
    k = 2
    m = len(matrix)
    spline = config["spline"]
    preds = np.empty((m, k))
    for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=fold_seed).split(matrix)):
        for j in range(k):
            model, _ = fit_fold(
                matrix[a, k:], matrix[a, j], spline[j], ncseed(1510, fold_seed, fold, j)
            )
            # Original evaluation passes the covariates and predictions through float32 tensors.
            with torch.no_grad():
                preds[b, j] = model(torch.tensor(matrix[b, k:], dtype=torch.float32)).cpu().numpy()
    return coefficient(matrix, fold_seed, preds)
