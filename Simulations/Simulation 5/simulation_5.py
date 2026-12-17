"""Simulation 5. Five nearest neighbors and constrained regression.

Run with Python 3.12 from this folder:
    python -m pip install numpy==1.26.4 scipy==1.12.0 numba==0.65.0 threadpoolctl==3.5.0 matplotlib==3.10.0
    python simulation_5.py

Compare two estimates on the same synthetic draws. The real population has
a shared independent sign and coefficient zero. Replacing that sign with
sign(sin(2*pi*k*Z)) gives a synthetic population with coefficient -1.
Each of 20 settings uses 30 samples of 400,000 observations.

Outputs are saved in outputs/. Use --figure-only to redraw the PDF from
the included CSVs, or --workers 1 for a serial run.
"""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import quad
from scipy.linalg import cholesky_banded, cho_solve_banded
from threadpoolctl import threadpool_limits

OUTPUTS = Path(os.environ.get("DOWNSTREAM_BUILD", Path(__file__).resolve().parent / "outputs"))

ALPHAS = (0.25, 0.5, 1.0, 2.0)
FREQUENCIES = (1, 8, 64, 512, 4096)
SAMPLE_SIZE = 400_000
REPLICATIONS = 30
NEIGHBORS = 5
L, B, C = 13.0, 3.0, 2.0

# 1. Regression functions and coupling bounds

def h(z, alpha):
    t = 2*z-1
    return t*np.abs(t) if alpha == 2 else np.abs(t)**alpha


def coupling_cost(alpha, frequency, mean_scale_sum=2.0):
    """Upper bound on W1 from matching the two signs within each period."""
    if frequency == 1:
        change = 0.
        for sign in (1, -1):
            def integrand(v):
                source = v/2 if sign == 1 else (1+v)/2
                return abs(float(h(np.asarray(source), alpha)-h(np.asarray(v), alpha)))
            change += 0.5*quad(integrand, 0, 1, points=[0.25, 1/3, 0.5, 2/3, 0.75], epsabs=1e-11)[0]
    else:
        if frequency % 2:
            raise ValueError('Analytic coupling formula requires even frequencies or frequency=1')
        edges = np.arange(frequency+1)/frequency
        mid = (np.arange(frequency)+0.5)/frequency
        def primitive(z):
            t = 2*z-1
            if alpha == 2:
                return np.abs(t)**3/6
            return np.sign(t)*np.abs(t)**(alpha+1)/(2*(alpha+1))
        change = float(np.sum(np.abs(primitive(edges[1:])-2*primitive(mid)+primitive(edges[:-1]))))
    return 1/(4*frequency)+mean_scale_sum*change



# 2. Nearest-neighbor windows and constrained linear splines

@njit(nogil=True)
def nearest_starts(sorted_z, queries, neighbors):
    """Exact equal-weight KNN windows in one dimension."""
    starts = np.empty(len(queries), dtype=np.int64)
    n = len(sorted_z)
    for i in range(len(queries)):
        lo, hi = 0, n-neighbors
        z = queries[i]
        while lo < hi:
            mid = (lo+hi)//2
            if z-sorted_z[mid] > sorted_z[mid+neighbors]-z:
                lo = mid+1
            else:
                hi = mid
        starts[i] = lo
    return starts


def fit_knn_pair(z, x, y, query):
    """The training points nearest a query form one contiguous sorted window."""
    order = np.argsort(z)
    start = nearest_starts(z[order], query, NEIGHBORS)
    predictions = []
    for response in (x, y):
        cumulative = np.r_[0.0, np.cumsum(response[order])]
        predictions.append((cumulative[start + NEIGHBORS] - cumulative[start]) / NEIGHBORS)
    return predictions


def hat_coordinates(z, k):
    scaled = np.clip(z, 0, 1)*k
    left = np.minimum(scaled.astype(int), k-1)
    return left, scaled-left


def sufficient_statistics(z, response, k):
    """Gram matrix and response products without an m-by-K dense matrix."""
    left, t = hat_coordinates(z, k)
    diagonal = (np.bincount(left, (1-t)**2, minlength=k+1)
                + np.bincount(left+1, t*t, minlength=k+1))
    off = np.bincount(left, t*(1-t), minlength=k)
    rhs = (np.bincount(left, (1-t)*response, minlength=k+1)
           + np.bincount(left+1, t*response, minlength=k+1))
    return diagonal, off, rhs


def predict(z, knots):
    left, t = hat_coordinates(z, len(knots)-1)
    return knots[left]*(1-t)+knots[left+1]*t


def difference_transpose(v):
    return np.r_[-v[0], v[:-1]-v[1:], v[-1]]


def bounded_spline(z, y, intervals, alpha):
    """Minimize empirical squared loss over the exact order-2 spline class.

    |theta|<=2B and |diff theta|<=C*L*K^-min(alpha,1) are equivalent to
    the function range and Lipschitz bounds. No ridge changes the objective.
    """
    diagonal, off, rhs = sufficient_statistics(z, y, intervals)
    raw_band = np.zeros((2, intervals+1))
    raw_band[0] = diagonal
    raw_band[1, :-1] = off
    theta = cho_solve_banded((cholesky_banded(raw_band, lower=True), True), rhs)
    limit = C*L*intervals**(-min(alpha, 1))
    if np.max(np.abs(theta)) <= 2*B and np.max(np.abs(np.diff(theta))) <= limit:
        return theta, dict(iterations=0, primal_residual=0., stationarity_residual=0.,
                           max_abs_knot=float(np.max(np.abs(theta))),
                           max_abs_difference=float(np.max(np.abs(np.diff(theta)))),
                           difference_bound=limit)
    rho = float(diagonal.mean())
    counts = np.full(intervals+1, 2.)
    counts[[0, -1]] = 1.
    band = raw_band.copy()
    band[0] += rho*(1+counts)
    band[1, :-1] -= rho
    chol = cholesky_banded(band, lower=True)
    value = np.clip(theta, -2*B, 2*B)
    diff = np.clip(np.diff(theta), -limit, limit)
    dual_value, dual_diff = np.zeros_like(theta), np.zeros(intervals)
    scale = max(1., float(np.max(np.abs(rhs))))
    for iteration in range(1, 20001):
        theta = cho_solve_banded((chol, True),
            rhs+rho*(value-dual_value+difference_transpose(diff-dual_diff)))
        dt = np.diff(theta)
        previous_value, previous_diff = value.copy(), diff.copy()
        value = np.clip(theta+dual_value, -2*B, 2*B)
        diff = np.clip(dt+dual_diff, -limit, limit)
        dual_value += theta-value
        dual_diff += dt-diff
        primal = max(float(np.max(np.abs(theta-value))), float(np.max(np.abs(dt-diff))))
        dual = float(np.max(np.abs(rho*(value-previous_value+difference_transpose(diff-previous_diff)))))
        if primal < 1e-8 and dual < 1e-9*scale:
            return theta, dict(iterations=iteration, primal_residual=primal,
                stationarity_residual=dual/scale,
                max_abs_knot=float(np.max(np.abs(theta))),
                max_abs_difference=float(np.max(np.abs(dt))), difference_bound=limit)
    raise RuntimeError(f'QP did not converge for alpha={alpha}, K={intervals}')


def intervals_for(alpha, m, r):
    fitting = (m/np.log(m))**(1/(2*alpha+1))
    if alpha < 1:
        fitting = min(fitting, r**(-1/(1+alpha)))
    return max(2, int(np.ceil(fitting)))


# 3. Paired, cross-fitted estimates

def replicate(task):
    alpha, frequency, rep = task
    m = SAMPLE_SIZE
    seed = [20261105, 903, frequency, rep]
    if alpha != 1:
        seed.append(int(alpha*100))
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    z = rng.random(m)
    ux, uy = np.array([[1., -1.], [-1., 1.]])[rng.integers(0, 2, size=m)].T
    hz = h(z, alpha)
    d = np.sign(np.sin(2*np.pi*frequency*z))
    x, y = hz+ux+d, hz+uy+d
    true_mean = hz+d
    bound = coupling_cost(alpha, frequency)
    intervals = intervals_for(alpha, m, bound)
    folds = np.array_split(rng.permutation(m), 2)
    fitted = {name: np.empty((2, m)) for name in ('ordinary', 'constrained')}
    diagnostics, empty_training_chunks = [], []
    for test, train in (folds, folds[::-1]):
        knn_predictions = fit_knn_pair(z[train], x[train], y[train], z[test])
        occupancy = np.bincount(np.minimum((z[train]*2*frequency).astype(int), 2*frequency-1),
                                minlength=2*frequency)
        empty_training_chunks.append(int(np.sum(occupancy == 0)))
        for j, response in enumerate((x, y)):
            knots, diag = bounded_spline(z[train], response[train], intervals, alpha)
            diagnostics.append(diag)
            fitted['ordinary'][j, test] = knn_predictions[j]
            fitted['constrained'][j, test] = predict(z[test], knots)

    row = dict(alpha=alpha, frequency=frequency, replication=rep, m=m, intervals=intervals,
               neighbors=NEIGHBORS, empty_fold_1=empty_training_chunks[0],
               empty_fold_2=empty_training_chunks[1])
    # Record the worst value over both folds and both response fits.
    for field in diagnostics[0]:
        row[field] = max(d[field] for d in diagnostics)
    for name, predictions in fitted.items():
        rx, ry = x-predictions[0], y-predictions[1]
        row[name+'_beta'] = float(np.dot(rx, ry)/np.dot(rx, rx))
        for j, label in enumerate(('X', 'Y')):
            row[name+'_'+label+'_mean_mse'] = float(np.mean((predictions[j]-true_mean)**2))
    return row


def summarize(rows):
    """Average the paired estimates within each frequency and smoothness setting."""
    summary = []
    for alpha in ALPHAS:
        for frequency in FREQUENCIES:
            selected = [r for r in rows if r["alpha"] == alpha and r["frequency"] == frequency]
            row = dict(alpha=alpha, frequency=frequency, m=SAMPLE_SIZE,
                       replications=len(selected), intervals=selected[0]["intervals"],
                       w1_coupling_bound=coupling_cost(alpha, frequency),
                       neighbors_min=NEIGHBORS, neighbors_max=NEIGHBORS,
                       max_empty_training_sign_intervals=max(
                           max(r["empty_fold_1"], r["empty_fold_2"]) for r in selected))
            for name in ('ordinary', 'constrained'):
                betas = np.array([r[name+'_beta'] for r in selected])
                row[name+'_mean_beta'] = float(betas.mean())
                row[name+'_mean_beta_mcse'] = float(betas.std(ddof=1)/np.sqrt(len(betas)))
                row[name+'_rmse_to_real'] = float(np.sqrt(np.mean(betas**2)))
                for label in ('X', 'Y'):
                    row[name+'_'+label+'_mean_mse'] = float(np.mean([r[name+'_'+label+'_mean_mse'] for r in selected]))
            row["max_spline_range"] = max(r["max_abs_knot"] for r in selected)
            row["max_solver_primal_residual"] = max(r["primal_residual"] for r in selected)
            summary.append(row)
    return summary


def simulate(workers):
    # Compile the search before the workers start. Map preserves replication order.
    nearest_starts(np.array([0., 0.5, 1.]), np.array([0.2]), 1)
    rows = []
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for alpha in ALPHAS:
            for frequency in FREQUENCIES:
                tasks = [(alpha, frequency, r) for r in range(REPLICATIONS)]
                rows.extend(pool.map(replicate, tasks))
                print(f"Completed alpha={alpha}, frequency={frequency}", flush=True)
    summary = summarize(rows)
    bounds = []
    for k in FREQUENCIES:
        row = {"frequency": k}
        for r in summary:
            if r["frequency"] == k:
                row[f"alpha={r['alpha']:g}"] = format(r["w1_coupling_bound"], ".7f")
        bounds.append(row)
    write_csv("sim5_estimates.csv", rows)
    write_csv("sim5_summary.csv", summary)
    write_csv("sim5_coupling.csv", bounds)


# 4. Output and comparison figure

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

    from matplotlib.lines import Line2D

    rows = [{k: float(v) for k, v in row.items()} for row in read_csv(source / "sim5_summary.csv")]
    styles = (
        (0.25, "1/4", "#2a78d6", "o"),
        (0.5, "1/2", "#eb6834", "s"),
        (1, "1", "#1b9d70", "^"),
        (2, "2", "#4a3aa7", "D"),
    )
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    handles = []
    for alpha, label, color, marker in styles:
        group = sorted((r for r in rows if r["alpha"] == alpha), key=lambda r: r["frequency"])
        bounds = [r["w1_coupling_bound"] for r in group]
        # Use the Simulation 2 markers. Alternate the markers for alpha 1 and 2
        # where the estimates coincide, while drawing the lines through every point.
        constrained_marks = {1: [0, 1, 2, 4], 2: [0, 1, 3]}.get(alpha, 1)
        nn_marks = {1: (0, 2), 2: (1, 2)}.get(alpha, 1)
        for field, line, face, marks in (
            ("constrained_mean_beta", "-", color, constrained_marks),
            ("ordinary_mean_beta", "--", "none", nn_marks),
        ):
            ax.plot(bounds, [r[field] for r in group], color=color, linestyle=line,
                    linewidth=1.6, marker=marker, markersize=4.2, markerfacecolor=face,
                    markevery=marks)
        handles.append(Line2D([], [], color=color, linestyle="none", marker=marker,
                              markersize=4.2, label=rf"$\alpha={label}$"))
    for beta, label, offset in ((0, "Real coefficient", 4), (-1, "Synthetic coefficient", -4)):
        ax.axhline(beta, linestyle=":", color="#52514e", linewidth=1.0, zorder=1.8)
        ax.annotate(label, (0.99, beta), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, offset), textcoords="offset points", ha="right",
                    va="bottom" if offset > 0 else "top", fontsize=8.5, color="#52514e")
    for label, line in (("Constrained spline", "-"), ("5-NN", "--")):
        handles.append(Line2D([], [], color="#333333", linestyle=line, label=label))
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"upper bound on $W_1(P_k^{(\alpha)}, P_0^{(\alpha)})$")
    ax.set_ylabel("estimated coefficient")
    ax.set_yticks([-1, -0.75, -0.5, -0.25, 0])
    ax.set_ylim(-1.13, 0.13)
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d8d4", linewidth=0.55)
    ax.margins(x=0.035)
    ax.legend(handles=handles, loc="center right", ncol=3, frameon=False,
              fontsize=9.5, handlelength=2.0, handletextpad=0.45, columnspacing=0.9)
    fig.savefig(OUTPUTS / "sim5_combined_bound.pdf", metadata={"CreationDate": None})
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
    print(f"Simulation 5 outputs: {OUTPUTS.resolve()}")


if __name__ == "__main__":
    main()
