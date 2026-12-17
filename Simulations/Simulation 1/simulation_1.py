"""Simulation 1. Distributional convergence and failure of coefficient recovery.

Run with Python 3.12 from this folder:
    python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0
    python simulation_1.py

The script generates the real and synthetic samples from scratch. It saves
population quantities, replication estimates, the coefficient decomposition
at n = 4096, and the two-panel figure in outputs/. Use --figure-only to
redraw the figure from the two plotted CSVs, or --workers 1 for a serial run.
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy.linalg import cho_factor, cho_solve


AMPLITUDE = 0.5
SIZES = [2**j for j in range(6, 17)]
REPLICATIONS = 30
PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
OUTPUTS = Path(os.environ.get("DOWNSTREAM_BUILD", Path(__file__).parent / "outputs"))


# 1. Population laws and the choice of oscillation frequency

def coupling_bound(k):
    """Evaluate the maximum conditional CDF displacement on 20,001 points."""
    a = AMPLITUDE
    z = np.linspace(0, 1, 20001)
    first = (1 - np.cos(2 * np.pi * k * z)) / (2 * np.pi * k)
    second = -np.sin(4 * np.pi * k * z) / (8 * np.pi * k)
    bound = 0.0
    for x, y in PAIRS:
        shift = (a * (x + y) * first + a**2 * x * y * second) / (1 + a**2 * x * y / 2)
        bound = max(bound, np.max(np.abs(shift)))
    return bound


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


def gaussian_mmd(p, q):
    """Gaussian MMD with bandwidth one, using FFT convolution along Z."""
    size = len(p[1, 1])
    offsets = np.arange(1 - size, size) / size
    fft_size = 1 << int(np.ceil(np.log2(3 * size)))
    kernel = np.fft.rfft(np.exp(-offsets**2 / 2), fft_size)
    diff = {pair: (p[pair] - q[pair]) / size for pair in PAIRS}
    convolved = {}
    for pair in PAIRS:
        full = np.fft.irfft(np.fft.rfft(diff[pair], fft_size) * kernel, fft_size)
        convolved[pair] = full[size - 1:2 * size - 1]
    squared = 0.0
    for x, y in PAIRS:
        for u, v in PAIRS:
            weight = np.exp(-((x - u)**2 + (y - v)**2) / 2)
            squared += weight * np.dot(diff[x, y], convolved[u, v])
    return np.sqrt(max(squared, 0.0))


def decomposition(p, q):
    """Split A_Q times the coefficient change into population and nuisance terms."""
    _, mx, my, _, beta = conditional_moments(p)
    marginal, qx, qy, variance, beta_q = conditional_moments(q)

    def score(density):
        total = 0.0
        for x, y in PAIRS:
            residual = x - mx
            psi = residual * (y - my - beta * residual)
            total += np.mean(density[x, y] * psi)
        return total

    dx, dy = qx - mx, qy - my
    return dict(lhs=variance * (beta_q - beta), pop=score(q) - score(p),
                nuis=-np.mean(dx * (dy - beta * dx) * marginal), A_Q=variance)


def population_results():
    """Use midpoint quadrature with phase zero for the population comparisons."""
    a = AMPLITUDE
    z = (np.arange(2**18) + 0.5) / 2**18
    # Under P, Z is uniform and independent of (X,Y). The coefficient is 1/8.
    p = {(x, y): np.full_like(z, (1 + a**2 * x * y / 2) / 4) for x, y in PAIRS}
    beta_p = conditional_moments(p)[-1]
    rows = []
    # The target n^(-1/2) decreases, so previously rejected k stay infeasible.
    k = 1
    for n in SIZES:
        while coupling_bound(k) > n**-0.5:
            k += 1
        # Under Q, X and Y are conditionally independent given Z.
        s = a * np.sin(2 * np.pi * k * z)
        q = {(x, y): 0.25 * (1 + x * s) * (1 + y * s) for x, y in PAIRS}
        tv = 0.5 * sum(np.mean(np.abs(p[pair] - q[pair])) for pair in PAIRS)
        rows.append(dict(n=n, k=k, r_n=n**-0.5, W_inf=coupling_bound(k), TV=tv,
                         MMD=gaussian_mmd(p, q), beta_P=beta_p,
                         beta_hat=conditional_moments(q)[-1]))
        if n == 4096:
            identity = dict(n=n, **decomposition(p, q))
    return rows, identity


# 2. Piecewise linear regression and two-fold cross-fitting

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


def tuned_spline(z, response, rng):
    """Choose the number of intervals by 20% holdout error, then refit."""
    order = rng.permutation(len(z))
    count = int(0.2 * len(z))
    valid, train = order[:count], order[count:]
    z_train, y_train = z[train], response[train]
    best_error = np.inf
    for power in range(11):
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


# 3. Monte Carlo experiment

def binary_sample(mean, rng):
    """Draw signs in {-1, 1} with the specified conditional means."""
    return np.where(rng.random(mean.shape) < (1 + mean) / 2, 1.0, -1.0)


def replicate(n, m, k, seed):
    # Draw the phase before the real sample to preserve the original seed sequence.
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi)
    z = rng.random(n)
    x = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    y = binary_sample(AMPLITUDE**2 * x / 2, rng)
    real = coefficient(x, y, z, rng)

    z = rng.random(m)
    mean = AMPLITUDE * np.sin(2 * np.pi * k * z + phase)
    x = binary_sample(mean, rng)
    y = binary_sample(mean, rng)
    synthetic = coefficient(x, y, z, rng)
    return dict(n=n, m=m, k=k, seed=seed, real=real, synthetic=synthetic)


def monte_carlo(population, workers):
    jobs = []
    for j, row in enumerate(population):
        n = row["n"]
        for multiplier in (10, 100):
            if multiplier == 100 and n > 2**14:
                continue
            for r in range(REPLICATIONS):
                seed = 1000 * j + 100 * multiplier + r
                jobs.append(delayed(replicate)(n, multiplier * n, row["k"], seed))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=workers, verbose=5)(jobs)


# 4. Numerical results and figure

def write_csv(name, rows):
    with (OUTPUTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: int(v) if k in ("n", "m", "k", "seed") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def draw_figure(population, estimates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, red, green, purple = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
    ink, grey = "#0b0b0b", "#52514e"
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": grey,
        "axes.labelcolor": ink, "xtick.color": grey, "ytick.color": grey,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "lines.markersize": 4.2, "axes.grid": True, "grid.color": "#d9d8d4", "grid.linewidth": 0.5,
        "legend.frameon": False, "font.family": "serif", "mathtext.fontset": "cm",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.2, 2.25), constrained_layout=True)
    ns = np.array([row["n"] for row in population])
    left.loglog(ns, [r["W_inf"] for r in population], "o-", color=blue, label=r"$W_\infty$ bound")
    left.loglog(ns, [r["MMD"] for r in population], "s-", color=green, label="Gaussian MMD")
    left.loglog(ns, [r["TV"] for r in population], "^-", color=red, label="TV")
    left.plot(ns, 0.5 * population[0]["W_inf"] * (ns / ns[0])**-0.5,
              ls=":", color=grey, lw=1.0, label=r"slope $-1/2$")
    left.set_ylabel(r"distance between $P_0$ and $\widehat P_n$")
    left.set_ylim(1e-4, 1)
    left.set_title("(a) The learned law converges", loc="left", color=ink, fontsize=9)

    # The real-data curve uses the 30 real samples paired with m = 10n.
    groups = defaultdict(list)
    for row in estimates:
        groups[row["n"], row["m"] // row["n"]].append(row)
    for field, mult, color, marker, label in [
        ("synthetic", 10, red, "s-", r"synthetic, $m=10n$"),
        ("synthetic", 100, purple, "D-", r"synthetic, $m=100n$"),
        ("real", 10, blue, "o-", "real data"),
    ]:
        sizes = sorted(n for n, ratio in groups if ratio == mult)
        values = [[r[field] for r in groups[n, mult]] for n in sizes]
        right.errorbar(sizes, np.mean(values, axis=1), yerr=np.std(values, axis=1),
                       fmt=marker, color=color, capsize=2, lw=1.2, label=label)
    beta = population[0]["beta_P"]
    right.axhline(beta, color=grey, ls="--", lw=1.0)
    right.text(2e4, beta + 0.015, rf"$\beta_0={beta:g}$", color=grey, fontsize=7)
    right.set_xscale("log")
    right.set_ylim(-0.08, 0.3)
    right.set_ylabel("estimated coefficient")
    right.set_title("(b) The synthetic coefficient does not", loc="left", color=ink, fontsize=9)
    for axis in (left, right):
        axis.set_xlabel(r"sequence index $n$")
    left.legend(loc="lower left", ncol=2, fontsize=6.6)
    right.legend(loc="upper right", fontsize=6.6)
    fig.savefig(OUTPUTS / "sim1_failure.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8, help="Parallel simulation workers (default 8)")
    parser.add_argument("--figure-only", type=Path, nargs="?", const=OUTPUTS, metavar="DIR",
                        help="Redraw the PDF from existing CSVs (default: outputs/)")
    args = parser.parse_args()

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if args.figure_only is None:
        population, identity = population_results()
        estimates = monte_carlo(population, args.workers)
        write_csv("sim1_population.csv", population)
        write_csv("sim1_identity.csv", [identity])
        write_csv("sim1_estimates.csv", estimates)
    source = args.figure_only or OUTPUTS
    draw_figure(read_csv(source / "sim1_population.csv"), read_csv(source / "sim1_estimates.csv"))
    print(f"Simulation 1 outputs: {OUTPUTS.resolve()}")


if __name__ == "__main__":
    main()
