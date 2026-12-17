"""Simulation 3. Conditional generation and coefficient stability.

Run with Python 3.12 from this folder:
    python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0
    python simulation_3.py

The pair and mean-only generators perturb E[Y|X,Z] at rate n^(-1/2).
The mean-only generator also changes P(X=1|Z). The separate generator
preserves both conditional marginals but draws X and Y independently.
Compute the population coefficient and diagnostics by midpoint quadrature,
then estimate the coefficient on 20 releases per size and generator.

Outputs are saved in outputs/. Use --figure-only to redraw the PDF from
the included CSVs, or --workers 1 for a serial run.
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy.linalg import cho_factor, cho_solve

OUTPUTS = Path(os.environ.get("DOWNSTREAM_BUILD", Path(__file__).resolve().parent / "outputs"))

FAMILIES = ("pair", "mean-only", "separate")
SIZES = [2**j for j in range(6, 21)]
REPLICATIONS = 20

# 1. Conditional laws

BETA = 0.25


def mean_x(z):
    return 0.5 * np.sin(2 * np.pi * z)


def baseline(z):
    return 0.4 * np.cos(2 * np.pi * z)


PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def real_density(z):
    return {(x, y): 0.25 * (1 + x * mean_x(z)) * (1 + y * (BETA * x + baseline(z)))
            for x, y in PAIRS}


def conditional_law(family, n, z):
    """Return P(X=1|Z) and the two conditional outcome means indexed by X."""
    m, g = mean_x(z), baseline(z)
    px = 0.5 * (1 + m)
    if family == "separate":
        ell = BETA * m + g
        return px, {1: ell, -1: ell}
    k = int(np.ceil(np.sqrt(n)))
    wave = np.sin(2 * np.pi * k * z)
    error = n**-0.5 * (1 + wave)
    if family == "mean-only":
        px = np.clip(px + 0.3 * wave, 0.02, 0.98)
    return px, {1: BETA + g + error, -1: -BETA + g - error}


def synthetic_density(family, n, z):
    px, mu = conditional_law(family, n, z)
    return {(x, y): (px if x == 1 else 1 - px) * 0.5 * (1 + y * mu[x])
            for x, y in PAIRS}


# 2. Population coefficients and conditional discrepancies

def conditional_moments(density):
    """Return the marginal density of Z, conditional means, and PLM moments."""
    marginal = sum(density.values())
    probabilities = {pair: values / marginal for pair, values in density.items()}
    mx = sum(x * probabilities[x, y] for x, y in PAIRS)
    my = sum(y * probabilities[x, y] for x, y in PAIRS)
    exy = sum(x * y * probabilities[x, y] for x, y in PAIRS)
    variance = np.mean((1 - mx**2) * marginal)
    beta = np.mean((exy - mx * my) * marginal) / variance
    return marginal, mx, my, variance, beta


def w1_pairs(cP, cQ):
    """Pointwise W1 between two laws on {-1,1}^2 with ground cost |x-x'|+|y-y'|.

    The cost is twice the graph distance on the 4-cycle
    (1,1)-(1,-1)-(-1,-1)-(-1,1)-(1,1), for which optimal transport has the closed
    form 2 * min_c sum_i |S_i - c| with S_i the cumulative mass differences."""
    order = ((1, 1), (1, -1), (-1, -1), (-1, 1))
    d = np.stack([cQ[p] - cP[p] for p in order])
    S = np.cumsum(d, axis=0)
    med = np.median(S, axis=0)
    return 2.0 * np.sum(np.abs(S - med), axis=0)


def conditional_probabilities(density):
    marginal = sum(density.values())
    return {pair: values / marginal for pair, values in density.items()}


def population_row(family, n, z, p):
    q = synthetic_density(family, n, z)
    marginal, _, _, variance, beta = conditional_moments(q)
    cp, cq = conditional_probabilities(p), conditional_probabilities(q)
    pair_error = np.mean(w1_pairs(cp, cq) * marginal)
    squared = 0.0
    for x in (1, -1):
        px = cq[x, 1] + cq[x, -1]
        q_mean = (cq[x, 1] - cq[x, -1]) / px
        p_mean = (cp[x, 1] - cp[x, -1]) / (cp[x, 1] + cp[x, -1])
        squared += np.mean(px * (q_mean - p_mean)**2 * marginal)
    mean_error = np.sqrt(squared)
    tv = 0.5 * sum(np.mean(np.abs(p[pair] - q[pair])) for pair in PAIRS)
    error = abs(beta - BETA)
    return dict(fam=family, n=n, r_n=n**-0.5, err=error, beta_hat=beta, delta_pair=pair_error,
                delta_mean=mean_error, A_Q=variance, mean_bound=mean_error / np.sqrt(variance),
                TV=tv, ln_abs_beta_error=np.log(error))


# 3. Estimation and Monte Carlo study

def basis(z, intervals):
    """Left knot index and weight on the right knot for each observation."""
    position = np.clip(z, 0.0, 1.0) * intervals
    left = np.minimum(np.floor(position).astype(np.int64), intervals - 1)
    return left, position - left


def fit_spline(z, response, intervals):
    """Solve the normal equations using the two active basis functions per row."""
    j, right = basis(z, intervals)
    left = 1 - right
    size = intervals + 1
    diag = np.bincount(j, left**2, size) + np.bincount(j + 1, right**2, size)
    off = np.bincount(j, left * right, size)[:intervals]
    gram = np.diag(diag)
    index = np.arange(intervals)
    gram[index, index + 1] = gram[index + 1, index] = off
    rhs = np.bincount(j, left * response, size) + np.bincount(j + 1, right * response, size)
    # Keep the original ridge for intervals with very few observations.
    gram += 1e-10 * max(np.trace(gram), 1.0) / size * np.eye(size)
    return cho_solve(cho_factor(gram), rhs)


def predict(theta, z):
    j, right = basis(z, len(theta) - 1)
    return theta[j] * (1 - right) + theta[j + 1] * right


def tuned_spline(z, response, rng, max_power=10):
    """Choose the number of intervals by 20% holdout error, then refit."""
    order = rng.permutation(len(z))
    count = int(0.2 * len(z))
    valid, train = order[:count], order[count:]
    z_train, y_train = z[train], response[train]
    best_error = np.inf
    for power in range(max_power + 1):
        intervals = 2**power
        if intervals > max(len(train) // 5, 1):
            break
        theta = fit_spline(z_train, y_train, intervals)
        error = np.mean((response[valid] - predict(theta, z[valid]))**2)
        if error < best_error:
            best_error, best_intervals = error, intervals
    return fit_spline(z, response, best_intervals)


def coefficient(x, y, z, rng):
    """Regress pooled out-of-fold Y residuals on out-of-fold X residuals."""
    first, second = np.array_split(rng.permutation(len(z)), 2)
    numerator = denominator = 0.0
    for test, train in ((first, second), (second, first)):
        tx = tuned_spline(z[train], x[train], rng)
        ty = tuned_spline(z[train], y[train], rng)
        rx = x[test] - predict(tx, z[test])
        ry = y[test] - predict(ty, z[test])
        numerator += rx @ ry
        denominator += rx @ rx
    return numerator / denominator


def binary_sample(mean, rng):
    """Draw signs in {-1, 1} with the specified conditional means."""
    return np.where(rng.random(mean.shape) < (1 + mean) / 2, 1.0, -1.0)


def replicate(family, n, seed):
    rng = np.random.default_rng(seed)
    m = 100 * n
    z = rng.random(m)
    px, mu = conditional_law(family, n, z)
    x = np.where(rng.random(m) < px, 1.0, -1.0)
    y = binary_sample(np.where(x > 0, mu[1], mu[-1]), rng)
    return dict(fam=family, n=n, m=m, seed=seed, est=coefficient(x, y, z, rng))


def simulate(workers):
    z = (np.arange(2**18) + 0.5) / 2**18
    p = real_density(z)
    population = [population_row(family, n, z, p) for family in FAMILIES for n in SIZES]
    rates = []
    for family in FAMILIES:
        log_errors = [r["ln_abs_beta_error"] for r in population if r["fam"] == family]
        rates.append(dict(fam=family, rate=-np.polyfit(np.log(SIZES), log_errors, 1)[0]))

    jobs = [delayed(replicate)(family, n, 10**6 * i + 1000 * j + r)
            for i, family in enumerate(FAMILIES)
            for j, n in enumerate(SIZES[:9:2]) for r in range(REPLICATIONS)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        estimates = Parallel(n_jobs=workers, verbose=5)(jobs)
    write_csv("sim3_population.csv", population)
    write_csv("sim3_estimates.csv", estimates)
    write_csv("sim3_rates.csv", rates)


# 4. Numerical results and population figure

def write_csv(name, rows):
    with (OUTPUTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_figure(source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = read_csv(source / "sim3_population.csv")
    # The first two curves coincide. Alternate their markers at the actual n values.
    series = (
        ("pair", r"Accurate joint law of $(X,Y)\mid Z$", "#2a78d6", "o", "-", (0, 2)),
        ("mean-only", r"Accurate $\mathrm{E}[Y\mid X,Z]$", "#1b9d70", "^", (0, (4, 4)), (1, 2)),
        ("separate", r"Independent draws from $X\mid Z$ and $Y\mid Z$", "#eb6834", "s", "-", 1),
    )
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    for family, label, color, marker, style, marker_positions in series:
        rows = [r for r in points if r["fam"] == family]
        sizes = [int(r["n"]) for r in rows]
        errors = [float(r["ln_abs_beta_error"]) for r in rows]
        ax.plot(sizes, errors, color=color, linestyle=style, linewidth=1.6,
                marker=marker, markevery=marker_positions, markersize=4.2, label=label)

    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES[::2], [rf"$2^{{{power}}}$" for power in range(6, 21, 2)])
    ax.set_xlabel(r"sequence index $n$")
    ax.set_ylabel(r"$\log\,|\beta(\widehat{P}_n^{(j)})-\beta_0|$")
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d8d4", linewidth=0.55)
    ax.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=9.0)
    ax.margins(x=0.035, y=0.055)
    fig.savefig(OUTPUTS / "sim3_population_error.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers (default 8)")
    parser.add_argument("--figure-only", type=Path, nargs="?", const=OUTPUTS, metavar="DIR",
                        help="Redraw the PDF from existing CSVs (default: outputs/)")
    args = parser.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if args.figure_only is None:
        simulate(args.workers)
    draw_figure(args.figure_only or OUTPUTS)
    print(f"Simulation 3 outputs: {OUTPUTS.resolve()}")


if __name__ == "__main__":
    main()
