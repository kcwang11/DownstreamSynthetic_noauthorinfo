"""Fit the constrained spline regression on each training fold."""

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
import torch
from regressions.final_run.baseline.baseline import coefficient
from run import ncseed
from scipy import sparse
from scipy.sparse.linalg import factorized
from sklearn.model_selection import KFold


def spline_basis(z, intervals):
    """Main effects and pairs of continuous covariates, plus categorical contrasts."""
    n, side = len(z), intervals + 1
    blocks, constraints, axes, offset = [], [], [], 0
    terms = [(j,) for j in range(4)] + list(itertools.combinations(range(4), 2))
    for term in terms:
        zz = np.clip(z[:, term], 0, 1) * intervals
        lower = np.minimum(np.floor(zz).astype(int), intervals - 1)
        fraction = zz - lower
        bits = np.array(list(itertools.product([0, 1], repeat=len(term))))
        coords = lower[:, None, :] + bits[None, :, :]
        weights = np.where(
            bits[None, :, :], fraction[:, None, :], 1 - fraction[:, None, :]
        ).prod(2)
        columns = (
            coords[:, :, 0] if len(term) == 1 else coords[:, :, 0] * side + coords[:, :, 1]
        )
        dimension = side ** len(term)
        block = sparse.csr_matrix(
            (weights.ravel(), (np.repeat(np.arange(n), len(bits)), columns.ravel())),
            shape=(n, dimension),
        )
        blocks.append(block)
        for local_axis, global_axis in enumerate(term):
            for coord in itertools.product(range(side), repeat=len(term)):
                if coord[local_axis] == intervals:
                    continue
                other = list(coord)
                other[local_axis] += 1
                a = coord[0] if len(term) == 1 else coord[0] * side + coord[1]
                b = other[0] if len(term) == 1 else other[0] * side + other[1]
                constraints.append((offset + a, offset + b))
                axes.append(global_axis)
        offset += dimension
    blocks.append(sparse.csr_matrix(np.column_stack((np.ones(n), z[:, 4:]))))
    dimension = offset + 1 + z.shape[1] - 4
    rr = np.repeat(np.arange(len(constraints)), 2)
    cc = np.array(constraints).ravel()
    vv = np.tile([-1.0, 1.0], len(constraints))
    difference = sparse.csr_matrix((vv, (rr, cc)), shape=(len(constraints), dimension))
    return sparse.hstack(blocks, format="csr"), difference, np.array(axes)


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
    return spline_basis(z, k)


def fit(z, y, config, max_iterations=10000, certify=True):
    design, difference, axes = basis(z, config)
    dimension = design.shape[1]
    divisor = 4
    slope = np.asarray(config["bounds"])[axes] / (divisor * config["intervals"])
    # Tensor weights sum to1. NHANES has10 continuous terms, intercept,
    # and at most5 active categorical contrasts on its legal input domain.
    coefficient_bound = 40.0 / 16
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
    fitted = fit(z, y, config)
    return fitted, fitted.diagnostics


def spline_coefficient(matrix, params, fold_seed, config):
    k = 3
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
                preds[b, j] = (
                    model(torch.tensor(matrix[b, k:], dtype=torch.float32)).cpu().numpy()
                )
    return coefficient(matrix, params, fold_seed, preds)[0]
