"""Download NHANES components, harmonize the cohort and prepare the study samples."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import component

    component("data")
    raise SystemExit

import numpy as np
import pandas as pd

from run import LOCAL_DATA, SPLITS, VERIFY, ncseed, read

ROOT = LOCAL_DATA
ROOT.mkdir(parents=True, exist_ok=True)

CYCLES = list(zip(range(2007, 2018, 2), "EFGHIJ"))
COMPONENTS = ["DEMO", "BMX", "BPX", "HDL", "SMQ", "ALQ", "PAQ"]


def fetch(task):
    year, suffix, component = task
    name = f"{component}_{suffix}"
    url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
    path = ROOT / f"{name}.xpt"
    if path.exists():
        with path.open("rb") as stream:
            if stream.read(13) != b"HEADER RECORD":
                raise ValueError(f"Not XPORT: {path}")
    else:
        for attempt in range(3):
            try:
                payload = urllib.request.urlopen(url, timeout=45).read()
                if not payload.startswith(b"HEADER RECORD"):
                    raise ValueError(f"Not XPORT: {name}")
                path.write_bytes(payload)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    return path


def download():
    for year, suffix in CYCLES:
        for name in COMPONENTS:
            fetch((year, suffix, name))
    return ROOT


def harmonize(d, year):
    out = pd.DataFrame(index=d.index)
    out["age"] = d.RIDAGEYR
    out["sex"] = d.RIAGENDR.where(d.RIAGENDR.isin([1, 2]))
    out["race"] = d.RIDRETH1.where(d.RIDRETH1.isin([1, 2, 3, 4, 5]))
    out["poverty_income_ratio"] = d.INDFMPIR
    out["bmi"] = d.BMXBMI
    out["waist"] = d.BMXWAIST
    out["hdl"] = d.LBDHDD
    out["sbp"] = d[[f"BPXSY{i}" for i in [1, 2, 3]]].where(lambda x: x > 0).mean(axis=1)
    out["smoking"] = np.nan
    out.loc[d.SMQ020.eq(2), "smoking"] = 0
    out.loc[d.SMQ020.eq(1) & d.SMQ040.eq(3), "smoking"] = 1
    out.loc[d.SMQ020.eq(1) & d.SMQ040.isin([1, 2]), "smoking"] = 2
    out["alcohol_current"] = np.nan
    if "ALQ121" in d:
        out.loc[d.ALQ111.eq(2) | d.ALQ121.eq(0), "alcohol_current"] = 0
        out.loc[d.ALQ121.between(1, 10), "alcohol_current"] = 1
    else:
        out.loc[(d.ALQ101.eq(2) & d.ALQ110.eq(2)) | d.ALQ120Q.eq(0), "alcohol_current"] = 0
        out.loc[d.ALQ120Q.between(1, 365), "alcohol_current"] = 1
    # Leisure-time activity, preserving valid questionnaire skips as zero.
    mets = []
    for gate, days, minutes, intensity in [
        ("PAQ650", "PAQ655", "PAD660", 8),
        ("PAQ665", "PAQ670", "PAD675", 4),
    ]:
        v = pd.Series(np.nan, index=d.index)
        v.loc[d[gate].eq(2)] = 0
        valid = d[gate].eq(1) & d[days].between(1, 7) & d[minutes].between(10, 1439)
        v.loc[valid] = intensity * d.loc[valid, days] * d.loc[valid, minutes]
        mets.append(v)
    out["leisure_met_minutes_week"] = pd.concat(mets, axis=1).sum(axis=1, min_count=2)
    out["cycle"] = year
    out["mec_weight"] = d.WTMEC2YR
    out["pregnant_reported"] = d.RIDEXPRG.eq(1)
    return out


CONT = ["age", "poverty_income_ratio", "alcohol_quantity", "log_leisure_met_hours"]
CAT = {
    "sex": [1, 2],
    "race": [1, 2, 3, 4, 5],
    "smoking": [0, 1, 2],
    "alcohol_frequency": [0, 1, 2],
    "cycle": [2007, 2009, 2011, 2013, 2015, 2017],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build():
    RAW = download()
    tables, flow = [], []
    for year, suffix in CYCLES:
        d = pd.read_sas(RAW / f"DEMO_{suffix}.xpt", format="xport")
        for comp in COMPONENTS[1:]:
            d = d.merge(
                pd.read_sas(RAW / f"{comp}_{suffix}.xpt", format="xport"),
                on="SEQN",
                how="left",
                validate="one_to_one",
            )
        h = harmonize(d, year)
        h["person_id"] = d.SEQN
        h["alcohol_frequency"] = np.nan
        h["alcohol_quantity"] = np.nan
        # Common questionnaire-derived categories, not a claim of identical NHANES III coding.
        # Low lifetime exposure is explicitly combined with past-year non-drinking.
        if suffix == "J":
            zero = d.ALQ111.eq(2) | d.ALQ121.eq(0)
            current = d.ALQ121.between(1, 10)
            weekly = d.ALQ121.between(1, 5)
        else:
            zero = (d.ALQ101.eq(2) & d.ALQ110.eq(2)) | d.ALQ120Q.eq(0)
            current = d.ALQ120Q.between(1, 365) & d.ALQ120U.isin([1, 2, 3])
            days_year = d.ALQ120Q * d.ALQ120U.map({1: 52, 2: 12, 3: 1})
            weekly = current & days_year.ge(52)
        h.loc[zero, "alcohol_frequency"] = 0
        h.loc[current & ~weekly, "alcohol_frequency"] = 1
        h.loc[weekly, "alcohol_frequency"] = 2
        h.loc[zero, "alcohol_quantity"] = 0
        # Fifteen is a top code, retained as supplied by CDC; 777/999 are missing.
        valid_quantity = current & d.ALQ130.between(1, 15)
        h.loc[valid_quantity, "alcohol_quantity"] = d.loc[valid_quantity, "ALQ130"]
        h["log_leisure_met_hours"] = np.log1p(h.leisure_met_minutes_week / 60)
        base = h.age.ge(20) & h.mec_weight.gt(0) & ~h.pregnant_reported
        measured = base & h[["bmi", "waist", "hdl", "sbp"]].notna().all(axis=1)
        complete = measured & h[CONT + list(CAT)].notna().all(axis=1)
        eligible = complete & h.bmi.ge(18.5) & h.bmi.lt(35)
        row = {
            "cycle": year,
            "examined_adults_not_reported_pregnant": int(base.sum()),
            "measured_x_both_y": int(measured.sum()),
            "complete_z": int(complete.sum()),
            "bmi_scope": int(eligible.sum()),
        }
        flow.append(row)
        tables.append(h.loc[eligible].copy())
    frame = pd.concat(tables, ignore_index=True)
    assert frame.person_id.is_unique
    assert len(frame) >= 15000, (
        "Do not silently shrink training grid or change clinical eligibility"
    )
    # Randomized stratification into a single permutation. No outcome is consulted.
    rng = np.random.default_rng(2026110201)
    groups = [rng.permutation(g.index.to_numpy()) for _, g in frame.groupby(["cycle", "sex"])]
    order = []
    # Random interleaving gives proportional representation without selecting on Y.
    labels = np.concatenate([np.full(len(g), i) for i, g in enumerate(groups)])
    rng.shuffle(labels)
    offsets = np.zeros(len(groups), int)
    for group in labels:
        order.append(groups[group][offsets[group]])
        offsets[group] += 1
    order = np.asarray(order)
    construction = order[:4000]
    # Rule fixed before any inference: retain 8000 training people; fidelity pool 3000 minimum.
    hold_size = min(4000, len(frame) - 12000)
    holdout = order[4000 : 4000 + hold_size]
    pool = order[4000 + hold_size :]
    assert len(pool) >= 8000 and hold_size >= 3000
    loc = frame.iloc[construction][["bmi", "waist", "hdl", "sbp"] + CONT].mean().to_numpy()
    scale = (
        frame.iloc[construction][["bmi", "waist", "hdl", "sbp"] + CONT].std(ddof=0).to_numpy()
    )
    raw_cont = frame[CONT].to_numpy(float)
    # Fixed reference ranges for bounded spline coordinates; learned from construction only.
    lo = frame.iloc[construction][CONT].min().to_numpy()
    hi = frame.iloc[construction][CONT].max().to_numpy()
    zc = np.clip((raw_cont - lo) / (hi - lo), 0, 1)
    encoded, encoded_names, cat_groups = [zc], CONT.copy(), []
    offset = len(CONT)
    for name, levels in CAT.items():
        block = np.column_stack([frame[name].eq(level).to_numpy(float) for level in levels[1:]])
        encoded.append(block)
        cat_groups.append(list(range(offset, offset + block.shape[1])))
        encoded_names.extend([f"{name}={level}" for level in levels[1:]])
        offset += block.shape[1]
    matrix = np.column_stack(encoded)
    xy = (frame[["bmi", "waist", "hdl", "sbp"]].to_numpy(float) - loc[:4]) / scale[:4]
    assert np.isfinite(matrix).all() and np.isfinite(xy).all()
    out = ROOT / "cohort.npz"
    if out.exists():
        old = np.load(out)
        assert np.array_equal(old["person_id"], frame.person_id.to_numpy()), (
            "Existing cohort differs"
        )
        assert np.array_equal(old["z"], matrix), "Existing coding differs"
    else:
        np.savez_compressed(
            out,
            x=xy[:, :2],
            y=xy[:, 2:],
            z=matrix,
            weight=frame.mec_weight.to_numpy(),
            person_id=frame.person_id.to_numpy(),
            construction=construction,
            holdout=holdout,
            pool=pool,
            xy_location=loc[:4],
            xy_scale=scale[:4],
        )
    manifest = {
        "n": len(frame),
        "flow": flow,
        "z_dimension": matrix.shape[1],
        "z_columns": encoded_names,
        "continuous_z_columns": list(range(4)),
        "categorical_z_groups": cat_groups,
        "construction_n": len(construction),
        "holdout_n": len(holdout),
        "pool_n": len(pool),
        "cohort_sha256": sha(out),
        "preparation_source_sha256": sha(__file__),
        "scaling": {
            "xy_location": loc[:4].tolist(),
            "xy_scale": scale[:4].tolist(),
            "z_cont_min": lo.tolist(),
            "z_cont_max": hi.tolist(),
        },
        "coding": {
            "alcohol_frequency": "0=non-current or fewer than 12 lifetime drinks in older cycles; 1=current less than weekly; 2=weekly or more. J uses ALQ121 categories; earlier cycles use reported annual frequency.",
            "alcohol_quantity": "ALQ130 on drinking days; zero for frequency category zero; 15 is top-coded; refused/dont-know excluded",
            "activity": "log1p(leisure MET-hours/week), 8*vigorous and 4*moderate; valid no-activity skips zero; unresolved skips missing",
            "sbp": "Mean of available positive BPXSY1,2,3; one valid reading sufficient; source NHANES repeated-measure protocol",
            "pregnancy": "Exclude RIDEXPRG=1; unknown status retained and disclosed, not treated as confirmed non-pregnancy",
            "medication": "All medication groups retained; target is observed measurements, not untreated physiology",
            "race": "RIDRETH1 common five-category coding across cycles; no merging based on outcomes",
            "primary_law": "Unweighted empirical complete-case cohort; no national population inference",
        },
        "external_references": ["10.1093/ajcn/79.3.379", "10.1038/s41574-019-0310-7"],
        "no_association_or_generator_metric_used": True,
    }
    (ROOT / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in ["n", "z_dimension", "construction_n", "holdout_n", "pool_n", "flow"]
            },
            indent=2,
        )
    )


def values(data, indices, outcome):
    return np.column_stack(
        (data["x"][indices], data["y"][indices, outcome], data["z"][indices])
    )


def compressed(name):
    with gzip.open(SPLITS / name, "rt") as stream:
        return json.load(stream)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def raw_data():
    build()
    cohort = np.load(ROOT / "cohort.npz")
    cohort_hashes = read(SPLITS / "local/archive" / "cohort_arrays.json") if VERIFY else {}
    for key, expected in cohort_hashes.items():
        if digest(cohort[key]) != expected:
            raise ValueError(f"Different NHANES cohort array: {key}")
    inputs = {g: values(cohort, np.arange(len(cohort["x"])), g - 1) for g in (1, 2)}
    holdouts = compressed("nhanes_holdouts.json.gz")
    splits = compressed("splits.json.gz")
    hashes = read(SPLITS / "local/archive" / "array_hashes.json") if VERIFY else {}

    def save(name, **arrays):
        for column, array in arrays.items():
            if VERIFY and digest(array) != hashes[name][column]:
                raise ValueError(f"Different values or row order in {name}/{column}")
        np.savez_compressed(ROOT / (name + ".npz"), **arrays)

    for row in splits["development_groups"]:
        g, n, s = row["g"], row["n"], row["split"]
        matrix = inputs[g]
        save(
            f"dev_g{g}_n{n}_s{s}",
            train=matrix[row["fitting_indices"]],
            valid=matrix[row["validation_indices"]],
            reference=matrix[row["reference_indices"]],
        )
    for row in splits["pilot_records"] + splits["reporting_records"]:
        g, n, r = row["g"], row["n"], row["replication"]
        key = f"g{g}_n{n}_r{r}"
        ix = np.random.default_rng(ncseed(70, r)).permutation(cohort["pool"])[:n]
        test_ids = holdouts["orders"][holdouts["cases"][key]]
        save(
            "final_" + key,
            train=inputs[g][ix],
            test=inputs[g][test_ids[:2000]],
            other=inputs[g][test_ids[2000:]],
        )
    print("Rebuilt the development and reporting samples.")
