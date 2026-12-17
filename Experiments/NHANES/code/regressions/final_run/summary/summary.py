"""Collect complete runs, check the appendix table or plot the paper figure from the 180 coefficient rows."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run import component

    component("summary")
    raise SystemExit


import csv

import matplotlib
import numpy as np
from run import ROOT, case_key, logs, read, settings

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run import REPORT_REPS, RESULTS, SIZES
from scipy.stats import t

PUBLISHED = ROOT / "outputs"
OWNERS = {
    "ordinary": "baseline",
    "conditional": "baseline",
    "calibrated": "calibration",
    "constrained_spline": "splines",
    "constrained_nn": "groupsort",
}
FAMILIES = ("joint_ddpm", "conditional")
REPLICATIONS = len(REPORT_REPS)
OUTCOMES = {1: "hdl", 2: "sbp"}
COVARIATES = ("bmi", "waist")


def add_pair(row, method, values):
    if len(values) != 2:
        raise ValueError("Expected two coefficients")
    for name, value in zip(COVARIATES, values):
        column = f"{method}_{name}"
        if row.setdefault(column, value) != value:
            raise ValueError("Different real targets for one replication")


def csv_rows(name):
    path = RESULTS / name
    if not path.exists():
        path = PUBLISHED / name
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(name, rows):
    RESULTS.mkdir(exist_ok=True, parents=True)
    with (RESULTS / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect():
    """Aggregate only complete runs. Keep individual fit records in the owning log folders."""
    rows = []
    groups = {}
    for g, outcome in OUTCOMES.items():
        for n in SIZES:
            for r in REPORT_REPS:
                key = case_key(g, n, r)
                row = dict(group=g, outcome=outcome, n=n, replication=r, m=n * 20)
                for method, owner in OWNERS.items():
                    rec = read(logs(owner) / key / (method + ".json"))
                    if (rec["group"], rec["n"], rec["replication"], rec["method"]) != (
                        g,
                        n,
                        r,
                        method,
                    ):
                        raise ValueError(f"Wrong case or method in {key}/{method}")
                    add_pair(row, "beta_real", rec["target"])
                    add_pair(row, method, rec["estimate"])
                for family in FAMILIES:
                    metrics = read(logs("diagnostics") / key / (family + ".json"))
                    groups.setdefault((g, n, family), []).append(metrics)
                    if family == "joint_ddpm":
                        row["joint_heldout_w1"] = metrics["test_w1"]
                rows.append(row)
    publish(rows, appendix_rows(groups))


def rounded_table(diagnostics):
    result = []
    for d in sorted(
        diagnostics, key=lambda r: (FAMILIES.index(r["family"]), int(r["group"]), int(r["n"]))
    ):
        item = dict(family=d["family"], group=int(d["group"]), n=int(d["n"]))
        for col in ("train_mse", "test_mse", "train_w1", "test_w1", "ct"):
            item[col] = format(float(d[col]), ".3f" if col == "ct" else ".4f")
        for col in ("tolerance_matches", "generated_records"):
            item[col] = int(d[col])
        result.append(item)
    return result


def check_table():
    actual = rounded_table(csv_rows("appendix_diagnostics.csv"))
    if actual != settings("expected_diagnostics"):
        raise ValueError(
            "Diagnostics differ from the paper. See outputs/appendix_diagnostics.csv."
        )
    print("All 12 diagnostic rows match the paper.")


def compute(rows):
    keyed = {(int(row["group"]), int(row["n"]), int(row["replication"])): row for row in rows}
    expected = {(g, n, r) for g in OUTCOMES for n in SIZES for r in REPORT_REPS}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError("Expected 30 distinct replications for each outcome and sample size.")
    points = []
    for g, outcome in OUTCOMES.items():
        for n in SIZES:
            group = [keyed[g, n, r] for r in REPORT_REPS]
            if any(row["outcome"] != outcome for row in group):
                raise ValueError("Incorrect outcome label")
            if any(int(row["m"]) != 20 * n for row in group):
                raise ValueError("Unexpected synthetic sample size")
            for method in [*METHODS, "joint_heldout_w1"]:
                if method == "joint_heldout_w1":
                    values = [float(row[method]) for row in group]
                else:
                    values = [
                        np.mean(
                            [
                                (float(row[f"{method}_{c}"]) - float(row[f"beta_real_{c}"]))
                                ** 2
                                for c in COVARIATES
                            ]
                        )
                        for row in group
                    ]
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite result")
                mean = float(np.mean(values))
                se = float(np.std(values, ddof=1) / np.sqrt(REPLICATIONS))
                width = t.ppf(0.975, df=REPLICATIONS - 1) * se
                points.append(
                    dict(
                        group=g,
                        outcome=outcome,
                        n=n,
                        method=method,
                        metric="W1" if method == "joint_heldout_w1" else "coefficient_mse",
                        mean=mean,
                        standard_error=se,
                        lower_95=mean - width,
                        upper_95=mean + width,
                    )
                )
    return points


def publish(rows, diagnostics):
    points = compute(rows)
    table = rounded_table(diagnostics)
    save_csv("coefficients.csv", rows)
    save_csv("figure_data.csv", points)
    save_csv("appendix_diagnostics.csv", table)


def figure():
    points = compute(csv_rows("coefficients.csv"))
    save_csv("figure_data.csv", points)
    set_plot_style()
    fig, axes = plt.subplots(
        2, 2, figsize=(7.4, 5.9), width_ratios=(3.3, 1), sharey="col", layout="constrained"
    )
    for g, title in [(1, "HDL cholesterol"), (2, "Systolic blood pressure")]:
        stats = {}
        heldout = {}
        for row in points:
            if row["group"] != g:
                continue
            pair = (row["mean"], row["standard_error"])
            if row["metric"] == "W1":
                heldout[row["n"]] = pair
            else:
                stats[row["n"], row["method"]] = pair
        ax, ax_w1 = axes[g - 1]
        plot_remedy_panels(ax, ax_w1, stats, heldout)
        ax.set_title(title, loc="left", fontsize=11, pad=8)
    axes[0, 0].legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.005),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.1,
        columnspacing=0.9,
    )
    axes[0, 1].set_ylim(1.54, 1.65)
    axes[0, 1].set_yticks(np.arange(1.54, 1.65, 0.02))
    path = RESULTS / "nhanes_remedy_mse.pdf"
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    print(path)


METHODS = {
    "ordinary": "No remedy",
    "conditional": "Remedy 1",
    "calibrated": "Remedy 2",
    "constrained_spline": "Remedy 3\n(spline)",
    "constrained_nn": "Remedy 3\n(NN)",
}


def appendix_rows(records):
    output = []
    for (g, n, family), values in sorted(records.items()):
        if len(values) != REPLICATIONS:
            raise ValueError(f"Missing replications in group {g}, n={n}, {family}")
        row = dict(group=g, n=n, family=family)
        for key in ("train_mse", "test_mse", "train_w1", "test_w1", "ct"):
            row[key] = float(np.mean([r[key] for r in values]))
        for key in ("tolerance_matches", "generated_records"):
            row[key] = sum(r[key] for r in values)
        output.append(row)
    return output


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 10.5,
            "axes.edgecolor": "#52514e",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )


def plot_remedy_panels(ax, ax_w1, stats, heldout):
    x = np.arange(len(METHODS))
    critical = t.ppf(0.975, df=REPLICATIONS - 1)
    dot_style = dict(fmt="o", markersize=4.2, capsize=3.0, elinewidth=1.2, capthick=1.2)
    for n, color, offset in zip(SIZES, ("#2a78d6", "#eb6834", "#1b9d70"), (-0.19, 0, 0.19)):
        means, ses = np.asarray([stats[n, method] for method in METHODS]).T
        ax.errorbar(
            x + offset, means, yerr=critical * ses, color=color, label=rf"$n={n}$", **dot_style
        )
        mean_w1, se_w1 = heldout[n]
        ax_w1.errorbar(n, mean_w1, yerr=critical * se_w1, color=color, **dot_style)
    ax.set_xticks(x, METHODS.values())
    ax.set_xlim(-0.5, len(METHODS) - 0.5)
    ax.set_yscale("log")
    ax.set_ylabel(r"MSE of $\widetilde{\beta}$")
    ax_w1.set_xscale("log", base=4)
    ax_w1.set_xticks(SIZES, [str(n) for n in SIZES])
    ax_w1.minorticks_off()
    ax_w1.margins(x=0.18)
    ax_w1.set_xlabel(r"training size $n$")
    ax_w1.set_ylabel(r"held-out $W_1(\widehat{P}_n, P_0)$")
    for axis in (ax, ax_w1):
        axis.set_axisbelow(True)
        axis.grid(axis="y", which="major", color="#d9d8d4", linewidth=0.55)
