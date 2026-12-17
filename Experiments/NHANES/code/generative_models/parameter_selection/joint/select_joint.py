"""Select duration and regularization for the joint DDPM. The 8,000-row fits use the original energy-score grid."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("joint_search")
    raise SystemExit

import copy
import csv
import hashlib
import json
import os
import time
from itertools import product

import joblib
import numpy as np
import torch
from data.prepare import values
from generative_models.final_run.diagnostics.diagnostics import (
    exact_w1,
    partition,
    reference_score,
)
from generative_models.final_run.joint.joint import (
    energy_score,
    epsilon_losses,
    fit_checkpoints,
    fit_ddpm,
    seed,
)
from run import LOCAL_DATA, VERIFY, archive, logs, ncseed, read, settings, write
from run import development as construction_split
from threadpoolctl import threadpool_limits

DATA = LOCAL_DATA
RESULTS = logs("joint_search")
RUN = RESULTS / "nhanes_joint"
DDPMS = settings("joint_grid")
CHECKPOINTS = settings("joint_checkpoints")
CONFIGS = settings("joint_candidates")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    joblib.dump(data, temp, compress=0)
    os.replace(temp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize():
    torch.set_num_threads(1)
    global LIMITS
    LIMITS = threadpool_limits(limits=1)


def development(outcome, n, split):
    data = np.load(DATA / "cohort.npz")
    order = np.random.default_rng(seed(1, split)).permutation(data["construction"])
    indices = [order[:n], order[n : n + 1000], order[n + 1000 : n + 2000]]
    assert list(map(len, indices)) == [n, 1000, 1000]
    return [values(data, i, outcome) for i in indices], dict(
        training_indices=indices[0].tolist(),
        validation_indices=indices[1].tolist(),
        ct_reference_indices=indices[2].tolist(),
    )


def task(args):
    outcome, n, split, candidate = args
    config = CONFIGS[candidate]
    folder = RUN / "development" / f"o{outcome}_n{n}_s{split}_c{candidate}"
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        return json.loads(complete.read_text())
    (train, valid, p), indices = development(outcome, n, split)
    write(folder / "split.json", indices)
    loc = train.mean(0)
    scale = np.where(train.std(0) > 1e-8, train.std(0), 1.0)
    a, b = (train - loc) / scale, (p - loc) / scale
    km, tl, pl, history = partition(a, b, seed(2, n, split))

    def evaluate(update, generator):
        path = folder / f"u{update}.json"
        if path.exists():
            return
        start = time.time()
        losses = []
        se = []
        for i, x in enumerate((train, valid)):
            values = epsilon_losses(
                generator.net,
                x,
                loc,
                scale,
                generator.bars,
                draws=2,
                seed=seed(3, outcome, n, split, i),
            )
            per_row = values.astype(float).mean((0, 1))
            losses.append(float(per_row.mean()))
            se.append(float(per_row.std(ddof=1) / np.sqrt(len(per_row))))
        q = generator.generate(4000, seed(4, outcome, n, split))
        clean = (q - loc) / scale
        ct = [
            reference_score(a, b, part, tl, pl, km.predict(part))["ct"]
            for part in np.split(clean, 2)
        ]
        wt = []
        wv = []
        for draw in range(3):
            rng = np.random.default_rng(seed(5, outcome, n, split, draw))
            qi = q[rng.choice(len(q), 500, replace=False)]
            wt.append(exact_w1(train[rng.choice(len(train), 500, replace=False)], qi, "nhanes"))
            wv.append(exact_w1(valid[rng.choice(len(valid), 500, replace=False)], qi, "nhanes"))
        save(folder / f"u{update}.joblib", copy.deepcopy(generator))
        write(
            path,
            dict(
                outcome=outcome,
                n=n,
                split=split,
                candidate=candidate,
                updates=update,
                train_mse=losses[0],
                validation_mse=losses[1],
                validation_row_se=se[1],
                relative_gap_percent=100 * (losses[1] / losses[0] - 1),
                train_w1=float(np.mean(wt)),
                validation_w1=float(np.mean(wv)),
                ct_mean=float(np.mean(ct)),
                ct_draws=ct,
                cells=km.n_clusters,
                model_sha256=sha(folder / f"u{update}.joblib"),
                seconds=time.time() - start,
            ),
        )

    start = time.time()
    fit_checkpoints(
        train,
        config,
        seed(6, outcome, n, split),
        config.get("checkpoints", CHECKPOINTS),
        evaluate,
    )
    result = dict(
        outcome=outcome, n=n, split=split, candidate=candidate, seconds=time.time() - start
    )
    write(complete, result)
    return result


def summarize():
    rows = [json.loads(p.read_text()) for p in (RUN / "development").glob("*/u*.json")]
    if not rows:
        return
    rows.sort(key=lambda r: (r["outcome"], r["n"], r["candidate"], r["updates"], r["split"]))
    write_csv(RUN / "development.csv", rows)
    result = []
    keys = sorted({(r["outcome"], r["n"], r["candidate"], r["updates"]) for r in rows})
    for outcome, n, c, u in keys:
        g = [
            r
            for r in rows
            if (r["outcome"], r["n"], r["candidate"], r["updates"]) == (outcome, n, c, u)
        ]
        if len(g) != 3:
            continue
        row = dict(outcome=outcome, n=n, candidate=c, updates=u, splits=3)
        for k in [
            "train_mse",
            "validation_mse",
            "relative_gap_percent",
            "train_w1",
            "validation_w1",
            "ct_mean",
        ]:
            x = np.array([r[k] for r in g])
            row[k] = float(x.mean())
            row[k + "_split_se"] = float(x.std(ddof=1) / np.sqrt(3))
        result.append(row)
    if result:
        write_csv(RUN / "development_summary.csv", result)
    return result


def ddpm_task(exp, outcome, candidate, split_seed, groups):
    path = RESULTS / "nhanes_original" / f"{exp}_{outcome}_ddpm_c{candidate}_s{split_seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    start = time.time()
    train, valid = construction_split(outcome + 1, split_seed)
    model = fit_ddpm(train, DDPMS[candidate], ncseed(120, split_seed), groups)
    syn = model.generate(2048, ncseed(121, split_seed))
    score = energy_score(syn, valid, ncseed(122, split_seed))
    record = dict(
        experiment=exp,
        outcome=outcome,
        candidate=candidate,
        split_seed=split_seed,
        energy_score=score,
        objective="joint_validation_energy_score_after_legal_category_decoding",
        seconds=time.time() - start,
    )
    write(path, record)
    return record


def joint_nhanes(g, n):
    torch.set_num_threads(1)
    o = g - 1
    if n == 8000:
        groups = read(DATA / "cohort_manifest.json")["categorical_z_groups"]
        candidates = []
        for c in range(len(DDPMS)):
            rows = [ddpm_task("observed", o, c, s, groups) for s in (0, 1)]
            candidates.append(float(np.mean([r["energy_score"] for r in rows])))
        choice = DDPMS[int(np.argmin(candidates))]
        if VERIFY:
            ref = read(archive("joint_search") / f"nhanes_original_{o}.json")
            assert choice == ref["ddpm"]
        write(
            RESULTS / "nhanes_original" / f"selected_o{o}.json",
            dict(ddpm=choice, scores=candidates),
        )
        return
    initialize()
    for c, s in product(range(len(CONFIGS)), range(3)):
        task((o, n, s, c))
    rows = [r for r in summarize() if (r["outcome"], r["n"]) == (o, n)]
    best = min(r["validation_mse"] for r in rows)
    eligible = [r for r in rows if r["validation_mse"] <= best * (1 + 0.10)]
    preferred = [r for r in eligible if r["ct_mean"] >= 0] or eligible
    anchor = min(preferred, key=lambda r: abs(r["ct_mean"]))
    comp = [
        r
        for r in preferred
        if abs(r["ct_mean"]) <= abs(anchor["ct_mean"]) + anchor["ct_mean_split_se"]
    ]
    fit = min(comp, key=lambda r: r["validation_mse"])
    close = [
        r
        for r in comp
        if r["validation_mse"] <= fit["validation_mse"] + fit["validation_mse_split_se"]
    ]
    winner = min(
        close,
        key=lambda r: (r["validation_w1"], r["validation_mse"], r["updates"], r["candidate"]),
    )
    if VERIFY:
        ref = read(archive("joint_search") / "nhanes_joint.json")["groups"][f"o{o}_n{n}"]
        assert (winner["candidate"], winner["updates"]) == (ref["candidate"], ref["updates"])
    write(RUN / f"selected_o{o}_n{n}.json", winner)
