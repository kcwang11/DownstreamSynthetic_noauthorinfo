"""Simulation 4. Calibration of a biased synthetic distribution.

Run with Python 3.12 from this folder:
    python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0
    python simulation_4.py

Vary the real, calibration-pilot and final sample sizes in turn, keeping
the other two at 2**20. Each of the 21 settings uses 30 independent seeds.
The synthetic distribution is a 70:30 mixture of the real law and a shared sign.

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

DELTA = 0.3
FIXED_SIZE = 2**20
SWEEP = [2**j for j in range(8, 21, 2)]
PANELS = ("n", "mcal", "m")
REPLICATIONS = 30

# 1. Real and synthetic populations

BETA = 0.25


def mean_x(z):
    return 0.5 * np.sin(2 * np.pi * z)


def baseline(z):
    return 0.4 * np.cos(2 * np.pi * z)


def sample_real(size, rng):
    z = rng.random(size)
    x = binary_sample(mean_x(z), rng)
    y = binary_sample(BETA * x + baseline(z), rng)
    return x, y, z


def sample_mixture(size, delta, rng):
    """Replace a fraction delta of the real pairs by a shared random sign."""
    x, y, z = sample_real(size, rng)
    shared = np.where(rng.random(size) < 0.5, 1.0, -1.0)
    swap = rng.random(size) < delta
    return np.where(swap, shared, x), np.where(swap, shared, y), z


PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def real_density(z):
    return {(x, y): 0.25 * (1 + x * mean_x(z)) * (1 + y * (BETA * x + baseline(z)))
            for x, y in PAIRS}


def mixture_density(p, delta):
    return {(x, y): (1 - delta) * p[x, y] + delta * (0.5 if x == y else 0.0)
            for x, y in PAIRS}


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


# 2. Spline estimation and cross-fitting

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



# 3. Calibration and Monte Carlo sweeps

def replicate(sweep, n, mcal, m, seed):
    rng = np.random.default_rng(seed)
    xr, yr, zr = sample_real(n, rng)
    real = coefficient(xr, yr, zr, rng)
    xp, yp, zp = sample_mixture(mcal, DELTA, rng)
    pilot = coefficient(xp, yp, zp, rng)
    # The pilot fit uses the six interval counts 1, 2, 4, 8, 16 and 32.
    theta = tuned_spline(zp, xp, rng, max_power=5)
    x, y, z = sample_mixture(m, DELTA, rng)
    adjusted = y + (real - pilot) * (x - predict(theta, z))
    calibrated = coefficient(x, adjusted, z, rng)
    uncalibrated = coefficient(x, y, z, rng)
    return dict(sweep=sweep, n=n, mcal=mcal, m=m, seed=seed, real=real,
                pilot=pilot, calibrated=calibrated, uncalibrated=uncalibrated)


def summarize(estimates):
    """Calculate each panel's RMSE and the slope over its first six sizes."""
    z = (np.arange(2**18) + 0.5) / 2**18
    beta_synthetic = conditional_moments(mixture_density(real_density(z), DELTA))[-1]
    rows, rates = [], []
    for sweep in PANELS:
        panel = []
        for size in SWEEP:
            group = [r for r in estimates if r["sweep"] == sweep and r[sweep] == size]

            def rmse(key):
                values = np.array([row[key] for row in group])
                return np.sqrt(np.mean((values - BETA)**2))

            error = rmse("calibrated")
            panel.append(dict(varied_quantity=sweep, sample_size=size, replications=len(group),
                              calibrated_rmse=error, ln_calibrated_rmse=np.log(error),
                              uncalibrated_rmse=rmse("uncalibrated"), real_rmse=rmse("real"),
                              included_in_slope_fit=size < FIXED_SIZE))
        slope = np.polyfit(np.log(SWEEP[:-1]), [r["ln_calibrated_rmse"] for r in panel[:-1]], 1)[0]
        rates.append(dict(varied_quantity=sweep, slope=slope, beta_real=BETA, beta_hat_pop=beta_synthetic))
        rows.extend(panel)
    return rows, rates


def simulate(workers):
    jobs = []
    for i, sweep in enumerate(PANELS):
        for j, size in enumerate(SWEEP):
            sizes = {name: FIXED_SIZE for name in PANELS}
            sizes[sweep] = size
            for r in range(REPLICATIONS):
                seed = 10**6 * i + 1000 * j + r
                jobs.append(delayed(replicate)(sweep, **sizes, seed=seed))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        estimates = Parallel(n_jobs=workers, verbose=5)(jobs)
    summary, rates = summarize(estimates)
    write_csv("sim4_estimates.csv", estimates)
    write_csv("sim4_summary.csv", summary)
    write_csv("sim4_rates.csv", rates)


# 4. Numerical results and three-panel figure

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

    C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
    INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
    plt.rcParams.update({
        'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.0,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.edgecolor': INK2,
        'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
        'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.5,
        'lines.markersize': 4.2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
        'legend.frameon': False, 'font.family': 'serif', 'mathtext.fontset': 'cm',
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })
    rows = read_csv(source / "sim4_summary.csv")
    panels = (("n", r"Real sample size $n$"),
              ("mcal", r"Pilot sample size $m_{\rm cal}$"),
              ("m", r"Final synthetic sample size $m$"))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
    fig.subplots_adjust(left=0.092, right=0.995, top=0.975, bottom=0.32, wspace=0.14)
    for ax, (sweep, xlabel) in zip(axes, panels):
        results = [r for r in rows if r["varied_quantity"] == sweep]
        sizes = np.array([int(r["sample_size"]) for r in results])
        calibrated = [float(r["calibrated_rmse"]) for r in results]
        ax.loglog(sizes, calibrated, "o-", color=C1, label="Calibrated")
        ax.loglog(sizes, [float(r["uncalibrated_rmse"]) for r in results], "s--", color=C2, mfc="none",
                  lw=1.0, label="Uncalibrated")
        if sweep == "n":
            ax.loglog(sizes, [float(r["real_rmse"]) for r in results], "^", color=C3, mfc="none",
                      label=r"Real-data estimate $\widehat{\beta}_n$")
        # Keep the original reference-line height for each sweep.
        reference = 0.7 * calibrated[0] * (sizes / sizes[0])**(-0.5)
        ax.loglog(sizes, reference, ":", color="black", lw=1.1,
                  label=r"Reference slope $-1/2$")
        ax.set_xlabel(xlabel)

    axes[0].set_ylabel(r"RMSE relative to $\beta_0=0.25$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               handlelength=2.5, columnspacing=1.7, bbox_to_anchor=(0.5, 0.01))
    fig.savefig(OUTPUTS / "sim4_calibration_three_panels.pdf", metadata={"CreationDate": None})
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
    print(f"Simulation 4 outputs: {OUTPUTS.resolve()}")


if __name__ == "__main__":
    main()
