"""Download California Housing, scale covariates and rebuild the paper's sample splits."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import component

    component("data")
    raise SystemExit

import numpy as np

from run import LOCAL_DATA, SPLITS, VERIFY, housing_seed, read

SPLIT_SEED = 20261027
X_COLUMN = "MedInc"
Y_COLUMN = "MedHouseVal"
Z_COLUMNS = ("Latitude", "Longitude", "HouseAge")


@dataclass(frozen=True)
class TabularSample:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    row_indices: np.ndarray | None = None

    def validate(self) -> None:
        if self.x.ndim != 1 or self.y.ndim != 1 or self.z.ndim != 2:
            raise ValueError("x/y must be vectors and z must be a matrix")
        if self.z.shape != (self.x.size, 3) or self.y.size != self.x.size:
            raise ValueError("sample must have X, Y, and three Z coordinates")

    def matrix_xy_z(self) -> np.ndarray:
        self.validate()
        return np.column_stack((self.x, self.y, self.z))

    @classmethod
    def from_matrix_xy_z(cls, values: np.ndarray) -> "TabularSample":
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != 5:
            raise ValueError("values must have columns X, Y, Z1, Z2, Z3")
        return cls(values[:, 0], values[:, 1], values[:, 2:5])


@dataclass(frozen=True)
class ZRangeTransform:
    columns: tuple[str, str, str]
    minimum: np.ndarray
    maximum: np.ndarray

    def transform(self, raw_z: np.ndarray) -> np.ndarray:
        raw_z = np.asarray(raw_z, dtype=float)
        return (raw_z - self.minimum) / (self.maximum - self.minimum)

    def inverse_transform(self, normalized_z: np.ndarray) -> np.ndarray:
        normalized_z = np.asarray(normalized_z, dtype=float)
        return normalized_z * (self.maximum - self.minimum) + self.minimum

    def as_json(self) -> dict[str, object]:
        return {
            "columns": list(self.columns),
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
            "source": "full published California Housing dataset ranges",
        }


@dataclass(frozen=True)
class CaliforniaHousingSplit:
    full: TabularSample
    training_pool: TabularSample
    reference: TabularSample
    transform: ZRangeTransform
    training_indices: np.ndarray
    reference_indices: np.ndarray


def download():
    """Fetch the dataset once and reuse scikit-learn's local cache."""
    from sklearn.datasets import fetch_california_housing

    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    frame = fetch_california_housing(data_home=str(LOCAL_DATA), as_frame=True).frame
    if len(frame) != 20640:
        raise ValueError("Expected 20,640 census block groups.")
    return frame


def load_california_housing_split() -> CaliforniaHousingSplit:
    frame = download()
    raw_z = frame.loc[:, Z_COLUMNS].to_numpy(dtype=float)
    transform = ZRangeTransform(
        columns=Z_COLUMNS,
        minimum=np.min(raw_z, axis=0),
        maximum=np.max(raw_z, axis=0),
    )
    full = TabularSample(
        x=frame[X_COLUMN].to_numpy(dtype=float),
        y=frame[Y_COLUMN].to_numpy(dtype=float),
        z=transform.transform(raw_z),
        row_indices=np.arange(frame.shape[0], dtype=int),
    )
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled = rng.permutation(full.x.size)
    training_indices, reference_indices = np.array_split(shuffled, 2)

    def subset(indices: np.ndarray) -> TabularSample:
        return TabularSample(full.x[indices], full.y[indices], full.z[indices], indices.copy())

    if transform.as_json() != read(SPLITS / "z_transform.json"):
        raise ValueError("Different Housing covariate ranges")
    return CaliforniaHousingSplit(
        full=full,
        training_pool=subset(training_indices),
        reference=subset(reference_indices),
        transform=transform,
        training_indices=training_indices,
        reference_indices=reference_indices,
    )


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prepare():
    """Save development and reporting samples using the published row indices."""
    housing = load_california_housing_split().full.matrix_xy_z()
    inputs = {0: housing}
    splits = json.loads(gzip.decompress((SPLITS / "splits.json.gz").read_bytes()))
    hashes = read(SPLITS / "local/archive/array_hashes.json") if VERIFY else {}

    def save(name, **arrays):
        for column, array in arrays.items():
            if VERIFY and digest(array) != hashes[name][column]:
                raise ValueError(f"Different values or row order in {name}/{column}")
        np.savez_compressed(LOCAL_DATA / (name + ".npz"), **arrays)

    for row in splits["development_groups"]:
        g, n, s = row["g"], row["n"], row["split"]
        values = inputs[g]
        save(
            f"dev_g{g}_n{n}_s{s}",
            train=values[row["fitting_indices"]],
            valid=values[row["validation_indices"]],
            reference=values[row["reference_indices"]],
        )
    for row in splits["reporting_records"]:
        g, n, r = row["g"], row["n"], row["replication"]
        key = f"g{g}_n{n}_r{r}"
        ix = np.random.default_rng(housing_seed(n, r, 1)).choice(len(housing), n, replace=False)
        np.testing.assert_array_equal(ix, row["training_indices"])
        test_ids = row["indices"]
        save(
            "final_" + key,
            train=inputs[g][ix],
            test=inputs[g][test_ids[:2000]],
            other=inputs[g][test_ids[2000:]],
        )
    print("Rebuilt the development and reporting samples.")
