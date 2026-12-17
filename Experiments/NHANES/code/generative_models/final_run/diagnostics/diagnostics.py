"""Measure generator loss, Wasserstein distance and copying for each synthetic release."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("diagnostics")
    raise SystemExit


import io
import json
import warnings
import zipfile

import numpy as np
from run import LOCAL_DATA, SPLITS, case_key, data_file, logs, read, write
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, norm
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors as NN

# Data copying tests adapted from casey-meehan/data-copying, commit a0ba2db5b42d7f3b1093b44a9d42065f041a98d6.
# MIT License

# Copyright (c) 2020 Casey Meehan

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


def Zu(Pn, Qm, T):
    """Extracts distances to training nearest neighbor
    L(P_n), L(Q_m), and runs Z-scored Mann Whitney U-test.
    For the global test, this is used on the samples within each cell.

    Inputs:
        Pn: (n X d) np array representing test sample of
            length n (with dimension d)

        Qm: (m X d) np array representing generated sample of
            length n (with dimension d)

        T: (l X d) np array representing training sample of
            length l (with dimension d)

    Ouptuts:
        Zu: Z-scored U value. A large value >>0 indicates
            underfitting by Qm. A small value <<0 indicates.
    """
    m = Qm.shape[0]
    n = Pn.shape[0]

    # fit NN model to training sample to get distances to test and generated samples
    T_NN = NN(n_neighbors=1).fit(T)
    LQm, _ = T_NN.kneighbors(X=Qm, n_neighbors=1)
    LPn, _ = T_NN.kneighbors(X=Pn, n_neighbors=1)

    # Get Mann-Whitney U score and manually Z-score it using the conditions of null hypothesis H_0
    u, _ = mannwhitneyu(LQm, LPn, alternative="less")
    mean = (n * m / 2) - 0.5  # 0.5 is continuity correction
    std = np.sqrt(n * m * (n + m + 1) / 12)
    Z_u = (u - mean) / std
    return Z_u


def Zu_cells(Pn, Pn_cells, Qm, Qm_cells, T, T_cells):
    """Collects the Zu statistic in each of k cells.
    There should be >0 test (Pn) and train (T) samples in each of the cells.

    Inputs:
        Pn: (n X d) np array representing test sample of length
            n (with dimension d)

        Pn_cells: (1 X n) np array of integers indicating which
            of the k cells each sample belongs to

        Qm: (m X d) np array representing generated sample of
            length n (with dimension d)

        Qm_cells: (1 X m) np array of integers indicating which of the
            k cells each sample belongs to

        T: (l X d) np array representing training sample of
            length l (with dimension d)

        T_cells: (1 X l) np array of integers indicating which of the
            k cells each sample belongs to

    Outputs:
        Zus: length k np array, where entry i indicates the Zu score for cell i
    """
    # assume cells are labeled 0 to k-1
    k = len(np.unique(Pn_cells))
    Zu_cells = np.zeros(k)

    # get samples in each cell and collect Zu
    for i in range(k):
        Pn_cell_i = Pn[Pn_cells == i]
        Qm_cell_i = Qm[Qm_cells == i]
        T_cell_i = T[T_cells == i]
        # check that the cell has test and training samples present
        if len(Pn_cell_i) * len(T_cell_i) == 0:
            raise ValueError(
                "Cell {:n} lacks test samples and/or training samples. Consider reducing the number of cells in partition.".format(
                    i
                )
            )

        # if there are no generated samples present, add a 0 for Zu. This cell will be excluded in \Pi_\tau
        if len(Qm_cell_i) > 0:
            Zu_cells[i] = Zu(Pn_cell_i, Qm_cell_i, T_cell_i)
        else:
            Zu_cells[i] = 0
            print("cell {:n} unrepresented by Qm".format(i))

    return Zu_cells


def C_T(Pn, Pn_cells, Qm, Qm_cells, T, T_cells, tau):
    """Runs C_T test given samples and their respective cell labels.
    The C_T statistic is a weighted average of the in-cell Zu statistics, weighted
    by the share of test samples (Pn) in each cell. Cells with an insufficient number
    of generated samples (Qm) are not included in the statistic.

    Inputs:
        Pn: (n X d) np array representing test sample of length
            n (with dimension d)

        Pn_cells: (1 X n) np array of integers indicating which
            of the k cells each sample belongs to

        Qm: (m X d) np array representing generated sample of
            length n (with dimension d)

        Qm_cells: (1 X m) np array of integers indicating which of the
            k cells each sample belongs to

        T: (l X d) np array representing training sample of
            length l (with dimension d)

        T_cells: (1 X l) np array of integers indicating which of the
            k cells each sample belongs to

        tau: (scalar between 0 and 1) fraction of Qm samples that a
            cell needs to be included in C_T statistic.

    Outputs:
        C_T: The C_T statistic for the three samples Pn, Qm, T
    """

    m = Qm.shape[0]
    n = Pn.shape[0]
    k = np.max(np.unique(T_cells)) + 1  # number of cells

    # First, determine which of the cells have sufficient generated samples (Qm(pi) > tau)
    labels, cts = np.unique(Qm_cells, return_counts=True)
    Qm_cts = np.zeros(k)
    Qm_cts[labels.astype(int)] = cts  # put in order of cell label
    Qm_of_pi = Qm_cts / m
    Pi_tau = Qm_of_pi > tau  # binary array selecting which cells have sufficient samples

    # Get the fraction of test samples in each cell Pn(pi)
    labels, cts = np.unique(Pn_cells, return_counts=True)
    Pn_cts = np.zeros(k)
    Pn_cts[labels.astype(int)] = cts  # put in order of cell label
    Pn_of_pi = Pn_cts / n

    # Now get the in-cell Zu scores
    Zu_scores = Zu_cells(Pn, Pn_cells, Qm, Qm_cells, T, T_cells)

    # compute C_T:
    C_T = Pn_of_pi[Pi_tau].dot(Zu_scores[Pi_tau]) / np.sum(Pn_of_pi[Pi_tau])

    return C_T


def binning_test(Qm, Qm_cells, T, T_cells):
    """Runs the binning test (Richardson & Weiss, 2018).
    This checks the null hypothesis that the probability
    mass allocated to each cell (bin) is equal for the
    generative distribution (Q) and true distribution (P).
    See Appendix 7.4 in our paper for more details.

    Note: there should be >0 training (T) samples in each of the cells.

    Inputs:
        Qm: (m X d) np array representing generated sample of
            length n (with dimension d)

        Qm_cells: (1 X m) np array of integers indicating which of the
            k cells each sample belongs to

        T: (l X d) np array representing training sample of
            length l (with dimension d)

        T_cells: (1 X l) np array of integers indicating which of the
            k cells each sample belongs to

    Outputs:
        NDB_over: Fraction of cells with greater than 0.05 significance
            level (overrepresented by Q).

        NDB_under: Fraction of cells with less than the 0.05 significance
            level (underrepresented by Q).
    """
    l = T.shape[0]
    m = Qm.shape[0]

    # check that each cell has >0 training samples
    labels, cts = np.unique(T_cells, return_counts=True)
    k = len(labels)  # number of unique cells
    if np.product(cts) == 0:
        raise ValueError(
            "One of the cells in this partition has 0 training samples. Consider reducing the number of cells in the partition."
        )

    # get probability mass in each cell for T
    cts = cts[labels.astype(int)]  # put in order of cell label
    T_of_pi = cts / l

    # get probability mass in each cell for Q
    labels, cts = np.unique(Qm_cells, return_counts=True)
    cts = cts[labels.astype(int)]  # put in order of cell label
    Qm_of_pi = cts / m

    # compute number NDB over and NDB under
    p_hat = (l * T_of_pi + m * Qm_of_pi) / (l + m)  # normalizing constant
    Zpi = (Qm_of_pi - T_of_pi) / (np.sqrt(p_hat * (1 - p_hat) * ((1 / l) + (1 / m))))
    sig_vals_over = norm.sf(Zpi[Zpi > 0])
    NDB_over = np.sum(sig_vals_over < 0.05) / k
    sig_vals_under = norm.sf(np.abs(Zpi[Zpi < 0]))
    NDB_under = np.sum(sig_vals_under < 0.05) / k
    return NDB_over, NDB_under


# NHANES-specific partitions and recording precision.
def partition(train, test, random_state):
    """Fit on T only; reduce cells if the paper's occupancy requirement fails.

    Start at k=5, used in the authors' moons experiment. Neither generated
    records nor C_T scores influence this input-preparation choice.
    """
    history = []
    for cells in range(5, 0, -1):
        km = KMeans(n_clusters=cells, n_init=10, random_state=random_state).fit(train)
        tlabels = km.labels_
        plabels = km.predict(test)
        tcounts = np.bincount(tlabels, minlength=cells)
        pcounts = np.bincount(plabels, minlength=cells)
        history.append(
            dict(cells=cells, train_counts=tcounts.tolist(), test_counts=pcounts.tolist())
        )
        if min(tcounts.min(), pcounts.min()) >= 21:
            return km, tlabels, plabels, history
    raise ValueError("not enough records for populated reference partition")


def reference_score(train, test, generated, tlabels, plabels, qlabels):
    """Call the authors' implementation, including its continuity correction."""
    tau = 20 / len(generated)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Conversion of an array with ndim > 0",
            category=DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore", message=".*product.*deprecated", category=DeprecationWarning
        )
        score = float(C_T(test, plabels, generated, qlabels, train, tlabels, tau))
        # The reference baseline assumes all labels appear in Q. Do not modify
        # it to repair that assumption: record missing-bin cases explicitly.
        if len(np.unique(qlabels)) == len(np.unique(plabels)):
            over, under = binning_test(generated, qlabels, test, plabels)
        else:
            over = under = None
    if not np.isfinite(score):
        raise ValueError("nonfinite authors C_T")
    return dict(
        ct=score,
        ndb_over_fraction=None if over is None else float(over),
        ndb_under_fraction=None if under is None else float(under),
        represented_cells=int(
            np.sum(np.bincount(qlabels, minlength=int(tlabels.max()) + 1) > 20)
        ),
    )


def physical(values, dataset, outcome):
    """Undo experiment scaling; activity returns to derived MET-minutes/week.

    Undoing clipping recovers only the clipped value, not the pre-clipping value.
    Categories are copied without rounding, thresholding, or decoding.
    """
    result = np.array(values, dtype=float, copy=True)
    scaling = json.loads((LOCAL_DATA / "cohort_manifest.json").read_text())["scaling"]
    loc, scale = np.array(scaling["xy_location"]), np.array(scaling["xy_scale"])
    which = [0, 1, 2 if outcome == "hdl" else 3]
    result[:, :3] = result[:, :3] * scale[which] + loc[which]
    lo, hi = np.array(scaling["z_cont_min"]), np.array(scaling["z_cont_max"])
    result[:, 3:7] = result[:, 3:7] * (hi - lo) + lo
    result[:, 6] = np.expm1(result[:, 6]) * 60
    if not np.isfinite(result).all():
        raise ValueError("nonfinite inverse transformation")
    return result


def radii(dataset, outcome, category=None):
    # The exact cycle contrasts are the last five of the fourteen categories.
    # Baseline=2007; first contrast=2009; last four=2011 and later.
    early = not np.any(np.asarray(category)[-4:] == 1)
    return np.array(
        [
            0.005 if early else 0.05,
            0.05,
            0.5 if outcome == "hdl" else 1 / 6,
            0.5,
            0.005,
            0.5,
            2.0,
        ]
    )


def interval_mask(reference, queries, dataset, outcome, factor=1.0):
    """At least one SAME reference row must meet EVERY numeric/category condition."""
    d = 7
    result = np.zeros(len(queries), dtype=bool)
    categories = np.unique(reference[:, d:], axis=0)
    for category in categories:
        ti = np.all(reference[:, d:] == category, axis=1)
        qi = np.all(queries[:, d:] == category, axis=1)
        if not qi.any():
            continue
        radius = radii(dataset, outcome, category) * factor
        origin = reference[ti, :d].mean(axis=0)
        a = (reference[ti, :d] - origin) / radius
        b = (queries[qi, :d] - origin) / radius
        distance, _ = cKDTree(a).query(b, k=1, p=np.inf, workers=1)
        # Only floating-point arithmetic guard; no data-dependent substantive radius.
        guard = 128 * np.finfo(float).eps * max(1.0, np.max(np.abs(a)), np.max(np.abs(b)))
        result[qi] = distance <= 1.0 + guard
    return result


def transport_cost(a, b, k):
    import ot
    from scipy.spatial.distance import cdist

    cost = cdist(a[:, k:], b[:, k:])
    for start in range(0, len(a), 128):
        sl = slice(start, start + 128)
        if k == 2:
            cost[sl] += abs(a[sl, 0, None] - b[None, :, 0])
        else:
            cost[sl] += cdist(a[sl, :2], b[:, :2])
        cost[sl] += abs(a[sl, k - 1, None] - b[None, :, k - 1])
    result, details = ot.emd2(
        np.full(len(a), 1 / len(a)),
        np.full(len(b), 1 / len(b)),
        cost,
        numThreads=1,
        numItermax=10_000_000,
        log=True,
    )
    if details["warning"] or details["result_code"] != 1:
        raise ArithmeticError(details["warning"])
    return float(result)


def transport(g, n, r, family):
    key = case_key(g, n, r)
    outcome = "hdl" if g == 1 else "sbp"
    k = 3
    folder = logs("joint" if family == "joint_ddpm" else "conditional") / key
    a = np.load(data_file(g, n, r))
    train, test = a["train"], a["test"]
    with zipfile.ZipFile(SPLITS / "diagnostic_indices.zip") as archive:
        with np.load(io.BytesIO(archive.read(key + ".npz"))) as stored:
            indices = {name: stored[name] for name in stored.files}
    held = np.vstack((test, a["other"]))
    file = "joint" if family == "joint_ddpm" else "conditional"
    q = np.load(folder / (file + ".npz"))["diagnostic"]
    result = {"train_draws": [], "test_draws": []}
    for generated, training in zip(indices["generated_indices"], indices["training_indices"]):
        query = q[generated]
        result["train_draws"].append(transport_cost(train[training], query, k))
        result["test_draws"].append(transport_cost(held, query, k))
    result["train_w1"] = float(np.mean(result["train_draws"]))
    result["test_w1"] = float(np.mean(result["test_draws"]))
    loc = train.mean(0)
    spread = train.std(0)
    scale = (
        np.where(spread > 1e-8, spread, 1.0)
        if family == "joint_ddpm"
        else np.maximum(spread, 1e-8)
    )
    t, p, z = [(matrix - loc) / scale for matrix in (train, test, q)]
    km, tl, pl, _ = partition(t, p, int(indices["partition_seed"]))
    scores = [
        reference_score(t, p, block, tl, pl, km.predict(block))["ct"]
        for block in np.split(z, 10)
    ]
    train_original = physical(train, "nhanes", outcome)
    q_original = physical(q, "nhanes", outcome)
    matches = int(interval_mask(train_original, q_original, "nhanes", outcome).sum())
    result.update(
        read(folder / (file + "_loss.json")),
        ct=float(np.mean(scores)),
        tolerance_matches=matches,
        generated_records=len(q),
    )

    write(logs("diagnostics") / key / (family + ".json"), result)
    return result


# The parameter searches use matched 500-row samples.
import ot
from scipy.spatial.distance import cdist


def cost_matrix(first, second, dataset):
    if dataset == "nhanes":
        # Same block ground distance as nhanes_design.models.w1. Cohort arrays
        # already contain the frozen reserve-based XY and Z transformations.
        return (
            cdist(first[:, :2], second[:, :2])
            + cdist(first[:, 2:3], second[:, 2:3])
            + cdist(first[:, 3:], second[:, 3:])
        )
    raise ValueError(dataset)


def exact_w1(first, second, dataset):
    if len(first) != len(second):
        raise ValueError("matched record counts required")
    cost = cost_matrix(first, second, dataset)
    if not np.isfinite(cost).all():
        raise ValueError("nonfinite ground cost")
    mass = np.full(len(first), 1 / len(first))
    value, info = ot.emd2(mass, mass, cost, numThreads=1, numItermax=1000000, log=True)
    if info["result_code"] != 1 or info["warning"] is not None:
        raise ValueError(f"transport failed: {info}")
    return float(value)
