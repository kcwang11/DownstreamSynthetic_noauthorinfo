"""Fit the baseline cross-fitted regression on real, joint or conditional samples."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("baseline")
    raise SystemExit

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.model_selection import KFold

from data.prepare import TabularSample

LearnerName = Literal["hist_gradient_boosting", "extra_trees", "random_forest"]


@dataclass(frozen=True)
class NuisanceSettings:
    hgb_loss: str = "squared_error"
    hgb_learning_rate: float = 0.05
    hgb_max_iter: int = 300
    hgb_max_leaf_nodes: int = 31
    hgb_max_depth: int | None = None
    hgb_min_samples_leaf: int = 20
    hgb_l2_regularization: float = 1.0e-4
    hgb_max_bins: int = 255
    hgb_early_stopping: bool = False
    hgb_tolerance: float = 1.0e-7
    forest_n_estimators: int = 300
    forest_max_depth: int | None = None
    forest_min_samples_split: int = 2
    forest_min_samples_leaf: int = 2
    forest_max_features: float = 1.0
    forest_bootstrap: bool = True
    forest_n_jobs: int = -1
    extra_trees_bootstrap: bool = False

    def as_json(self) -> dict[str, object]:
        return asdict(self)


# The spline pilot used the original defaults. Table S9 uses the selected hgb_5 fit.
PRIMARY_NUISANCE_SETTINGS = NuisanceSettings()
FINAL_NUISANCE_SETTINGS = NuisanceSettings(
    hgb_max_iter=4000,
    hgb_learning_rate=0.01,
    hgb_max_leaf_nodes=15,
    hgb_min_samples_leaf=20,
    hgb_l2_regularization=1,
)


def make_nuisance_learner(name: LearnerName, settings: NuisanceSettings, random_seed: int):
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            loss=settings.hgb_loss,
            learning_rate=settings.hgb_learning_rate,
            max_iter=settings.hgb_max_iter,
            max_leaf_nodes=settings.hgb_max_leaf_nodes,
            max_depth=settings.hgb_max_depth,
            min_samples_leaf=settings.hgb_min_samples_leaf,
            l2_regularization=settings.hgb_l2_regularization,
            max_bins=settings.hgb_max_bins,
            early_stopping=settings.hgb_early_stopping,
            tol=settings.hgb_tolerance,
            random_state=random_seed,
        )
    common = dict(
        n_estimators=settings.forest_n_estimators,
        max_depth=settings.forest_max_depth,
        min_samples_split=settings.forest_min_samples_split,
        min_samples_leaf=settings.forest_min_samples_leaf,
        max_features=settings.forest_max_features,
        n_jobs=settings.forest_n_jobs,
        random_state=random_seed,
    )
    if name == "extra_trees":
        return ExtraTreesRegressor(bootstrap=settings.extra_trees_bootstrap, **common)
    if name == "random_forest":
        return RandomForestRegressor(bootstrap=settings.forest_bootstrap, **common)
    raise ValueError(f"unknown nuisance learner: {name}")


def cross_fitted_coefficient(
    sample: TabularSample,
    *,
    learner: LearnerName,
    settings: NuisanceSettings,
    random_seed: int,
    folds: int = 5,
) -> float:
    predicted_x, predicted_y = cross_fitted_nuisance_predictions(
        sample,
        learner=learner,
        settings=settings,
        fold_seed=random_seed,
        learner_seed=random_seed,
        folds=folds,
    )
    return coefficient_from_predictions(sample, predicted_x, predicted_y)


def cross_fitted_nuisance_predictions(
    sample: TabularSample,
    *,
    learner: LearnerName,
    settings: NuisanceSettings,
    fold_seed: int,
    learner_seed: int,
    folds: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return out-of-fold predictions with fold and learner RNGs separated."""

    sample.validate()
    splitter = KFold(n_splits=folds, shuffle=True, random_state=fold_seed)
    predicted_x = np.empty(sample.x.size, dtype=float)
    predicted_y = np.empty(sample.y.size, dtype=float)
    for fold, (training, evaluation) in enumerate(splitter.split(sample.z)):
        model_x = make_nuisance_learner(learner, settings, learner_seed + 2 * fold + 1)
        model_y = make_nuisance_learner(learner, settings, learner_seed + 2 * fold + 2)
        model_x.fit(sample.z[training], sample.x[training])
        model_y.fit(sample.z[training], sample.y[training])
        predicted_x[evaluation] = model_x.predict(sample.z[evaluation])
        predicted_y[evaluation] = model_y.predict(sample.z[evaluation])
    return predicted_x, predicted_y


def coefficient_from_predictions(
    sample: TabularSample,
    predicted_x: np.ndarray,
    predicted_y: np.ndarray,
) -> float:
    """Compute the residual-regression coefficient from supplied nuisance fits."""

    predicted_x = np.asarray(predicted_x, dtype=float)
    predicted_y = np.asarray(predicted_y, dtype=float)
    if predicted_x.shape != sample.x.shape or predicted_y.shape != sample.y.shape:
        raise ValueError("nuisance predictions must have one value per observation")
    residual_x = sample.x - predicted_x
    residual_y = sample.y - predicted_y
    denominator = float(residual_x @ residual_x)
    if denominator <= 0.0:
        raise ValueError("residual predictor variance is zero")
    return float((residual_x @ residual_y) / denominator)


def ordinary_coefficient(
    sample: TabularSample,
    random_seed: int,
    settings: NuisanceSettings = FINAL_NUISANCE_SETTINGS,
) -> float:
    return cross_fitted_coefficient(
        sample,
        learner="hist_gradient_boosting",
        settings=settings,
        random_seed=random_seed,
        folds=5,
    )


def coefficient(matrix, random_seed, pred=None):
    sample = TabularSample.from_matrix_xy_z(matrix)
    if pred is None:
        return np.array([ordinary_coefficient(sample, random_seed)])
    return np.array([coefficient_from_predictions(sample, *pred.T)])
