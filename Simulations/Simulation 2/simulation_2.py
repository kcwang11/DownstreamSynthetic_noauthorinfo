"""Simulation 2. Coefficient error and distributional distance.

Run with Python 3.12 from this folder:
    python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0
    python simulation_2.py

Compare a mixture and a family of within-cell transformations of Z.
The population calculation uses 2**18 midpoints. The finite-sample study
varies n at m = 100n, then varies m at n = 1024. The simulation uses the
same real population for every smoothness level.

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
from scipy.integrate import quad
from scipy.optimize import brentq, root

OUTPUTS = Path(os.environ.get("DOWNSTREAM_BUILD", Path(__file__).resolve().parent / "outputs"))

ALPHAS = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0, 3.0)
FAMILIES = ("mixture", "warp_0.25", "warp_0.5", "warp_1", "warp_2")
SIZES = [2**j for j in range(6, 25)]
SAMPLE_SIZES = (1000, 3162, 10000, 31623, 100000, 316228, 1000000, 3162278)

# 1. Population laws and sampling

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


def warp_F(u, a, sx, sy):
    return u + (a * (sx + sy) * (1 - np.cos(2 * np.pi * u)) / (2 * np.pi)
                - a * a * sx * sy * np.sin(4 * np.pi * u) / (8 * np.pi)) / (1 + 0.5 * a * a * sx * sy)


def warp_f(u, a, sx, sy):
    s = np.sin(2 * np.pi * u)
    return (1 + a * sx * s) * (1 + a * sy * s) / (1 + 0.5 * a * a * sx * sy)


def warped_density(z, a, k):
    """Transport Z within k equal cells, preserving the sign pair."""
    cells = np.floor(z * k)
    u = z * k - cells
    q = {}
    for x, y in PAIRS:
        original = (cells + warp_F(u, a, x, y)) / k
        p = 0.25 * (1 + x * mean_x(original)) * (1 + y * (BETA * x + baseline(original)))
        q[x, y] = p * warp_f(u, a, x, y)
    return q


def sample_warp(size, a, k, rng):
    x, y, z = sample_real(size, rng)
    grid = np.linspace(0, 1, 4001)
    cells = np.minimum(np.floor(z * k), k - 1)
    u = z * k - cells
    warped = np.empty_like(z)
    for sx, sy in PAIRS:
        mask = (x == sx) & (y == sy)
        warped[mask] = np.interp(u[mask], warp_F(grid, a, sx, sy), grid)
    return x, y, (cells + warped) / k


def parameters(family, n, w1_unit):
    """Choose the smallest frequency whose displacement bound is at most n^(-1/2)."""
    target = n**-0.5
    if family == "mixture":
        return dict(delta=target / w1_unit, k="", a="", cert=target)
    alpha = float(family.split("_")[1])
    grid = np.linspace(0, 1, 4001)

    def bound(k):
        a = 0.7 * k**(-alpha)
        return max(np.max(np.abs(warp_F(grid, a, x, y) - grid)) for x, y in PAIRS) / k

    lo, hi = 1, 2**14
    while lo < hi:
        mid = (lo + hi) // 2
        if bound(mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return dict(delta="", k=lo, a=0.7 * lo**(-alpha), cert=bound(lo))


# 2. Distributional distances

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


def total_variation(p, q):
    return 0.5 * sum(np.mean(np.abs(p[pair] - q[pair])) for pair in PAIRS)


# Within each sign pair the optimal coupling is monotone. For k >= 3
# the nonconstant Fourier modes average to zero across cells. Equal
# signs have total mass 5/8, opposite signs have total mass 3/8.
def warp_distance(row):
    a, k = row["a"], row["k"]
    if k < 3:
        raise ValueError("The cell averaging formula requires k >= 3.")

    # Interior zeros of warp_F(u)-u delimit the absolute-value integrals.
    crossing = brentq(lambda u: 4 * np.tan(np.pi * u) - a * np.cos(2 * np.pi * u), 0, 0.25)

    def area(y, zeros):
        return quad(lambda u: abs(warp_F(u, a, 1, y) - u), 0, 1,
                    points=zeros, epsabs=1e-14, epsrel=1e-13)[0]

    return (5 * area(1, [crossing]) + 3 * area(-1, [0.25, 0.5, 0.75])) / (8 * k)


# For the mixture, first move the opposite-sign mass at cost 3/4.
# Then balance excess diagonal mass on [c,d] and its half-period shift.
# The tent potential gives a dual check on the extra transport cost.
def mixture_constant():
    omega = 2 * np.pi

    def excess(z):
        return ((1 + 0.5 * np.sin(omega * z)) * (1.25 + 0.4 * np.cos(omega * z)) / 4
                - 0.5)

    def primitive(z):
        return (-3 * z / 16 - 5 * np.cos(omega * z) / (32 * omega)
                + np.sin(omega * z) / (10 * omega) - np.cos(2 * omega * z) / (80 * omega))

    def balance(endpoints):
        c, d = endpoints
        midpoint_value = primitive((c + d) / 2)
        return [primitive(c) - midpoint_value, primitive(d) - midpoint_value]

    solution = root(balance, [0.02, 0.26], tol=1e-12)
    c, d = solution.x
    t = (c + d) / 2
    if not (solution.success and 0 < c < t < 0.25 < d < 0.5
            and excess(c) < 0 < excess(t) and excess(d) < 0
            and np.max(np.abs(solution.fun)) < 1e-14):
        raise ArithmeticError("The endpoints did not satisfy the mass-balance conditions.")

    transport = quad(lambda z: abs(primitive(z) - primitive(c)), c, d, points=[t])[0]
    lower_bound = quad(lambda z: min(z - c, d - z) * excess(z), c, d, points=[t])[0]
    if abs(transport - lower_bound) > 1e-14:
        raise ArithmeticError("The transport cost and its lower bound disagree.")
    return 0.75 + 4 * transport


def population_results():
    z = (np.arange(2**18) + 0.5) / 2**18
    p = real_density(z)
    diagonal = {pair: np.full_like(z, 0.5 if pair[0] == pair[1] else 0.0) for pair in PAIRS}
    # The design uses a fixed-Z upper bound for selecting delta. The
    # horizontal axis uses the actual joint distance calculated below.
    marginal = sum(p.values())
    cond = {pair: p[pair] / marginal for pair in PAIRS}
    w1_unit = np.mean(w1_pairs(cond, diagonal) * marginal)
    exact = mixture_constant()
    units = dict(W1_unit=w1_unit, TV_unit=total_variation(p, diagonal), W1_exact=exact)
    rows = []
    for family in ["mixture"] + [f"warp_{a:g}" for a in ALPHAS]:
        for n in SIZES:
            info = parameters(family, n, w1_unit)
            if family == "mixture":
                q = mixture_density(p, info["delta"])
            else:
                q = warped_density(z, info["a"], info["k"])
            beta = conditional_moments(q)[-1]
            rows.append(dict(fam=family, n=n, r_n=n**-0.5, **info, beta_hat=beta,
                             err=abs(beta - BETA), TV=total_variation(p, q)))
    return rows, units


def plotted_series(rows, exact):
    points, rates = [], []
    # The same mixture appears for alpha = 1 and 2.
    for family in ("warp_0.25", "warp_0.5", "mixture"):
        group = [row for row in rows if row["fam"] == family]
        distances = [r["delta"] * exact if family == "mixture" else warp_distance(r)
                     for r in group]
        errors = np.log([row["err"] for row in group])
        certificates = [row["cert"] for row in group]
        rates.append(dict(family=family, certificate_slope=np.polyfit(np.log(certificates), errors, 1)[0],
                          W1_slope=np.polyfit(np.log(distances), errors, 1)[0]))
        for row, w1, error in zip(group, distances, errors):
            points.append(dict(family=family, n=row["n"], beta_Phat=row["beta_hat"],
                               W1=w1, ln_abs_beta_error=error))
    return points, rates


# 3. Cross-fitted regression and Monte Carlo designs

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


def replicate(info, m, seed):
    rng = np.random.default_rng(seed)
    if info["fam"] == "mixture":
        sample = sample_mixture(m, info["delta"], rng)
    else:
        sample = sample_warp(m, info["a"], info["k"], rng)
    return dict(fam=info["fam"], n=info["n"], m=m, seed=seed, est=coefficient(*sample, rng))


def simulate(workers):
    population, units = population_results()
    points, rates = plotted_series(population, units["W1_exact"])
    by_key = {(r["fam"], r["n"]): r for r in population}
    jobs = []
    for i, family in enumerate(FAMILIES):
        for j, n in enumerate(SIZES[:9:2]):
            for r in range(20):
                seed = 10**6 * i + 1000 * j + r
                jobs.append(delayed(replicate)(by_key[family, n], 100 * n, seed))
    for i, family in enumerate(FAMILIES):
        for j, m in enumerate(SAMPLE_SIZES):
            for r in range(30 if m <= 10**6 else 12):
                seed = 5 * 10**7 + 10**6 * i + 1000 * j + r
                jobs.append(delayed(replicate)(by_key[family, 1024], m, seed))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        estimates = Parallel(n_jobs=workers, verbose=5)(jobs)
    write_csv("sim2_population.csv", population)
    write_csv("sim2_mixture.csv", [units])
    write_csv("sim2_estimates.csv", estimates)
    write_csv("sim2_points.csv", points)
    write_csv("sim2_rates.csv", rates)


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

    points = read_csv(source / "sim2_points.csv")
    # The two mixture curves coincide. Alternate their marker positions and
    # overlay a dashed line on a solid one without changing any coordinates.
    series = (
        ("1/4", "warp_0.25", "#2a78d6", "o", "-", 1),
        ("1/2", "warp_0.5", "#eb6834", "s", "-", 1),
        ("1", "mixture", "#1b9d70", "^", "-", (0, 2)),
        ("2", "mixture", "#4a3aa7", "D", (0, (3.5, 3.5)), (1, 2)),
    )
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    for alpha, family, color, marker, line, marker_positions in series:
        rows = [r for r in points if r["family"] == family]
        w1 = [float(r["W1"]) for r in rows]
        log_error = [float(r["ln_abs_beta_error"]) for r in rows]
        ax.plot(w1, log_error, color=color, linestyle=line, linewidth=1.6,
                marker=marker, markevery=marker_positions, markersize=4.2,
                label=rf"$\alpha={alpha}$")

    ax.set_xscale("log")
    ax.set_xlabel(r"$W_1(\widehat{P}_n,P_0)$")
    ax.set_ylabel(r"$\log\,|\beta(\widehat{P}_n)-\beta_0|$")
    ax.invert_xaxis()
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d8d4", linewidth=0.55)
    ax.legend(loc="lower left", ncol=2, frameon=False, handlelength=2.4,
              columnspacing=1.4, borderaxespad=0.45, fontsize=9.5)
    ax.margins(x=0.035, y=0.055)
    fig.savefig(OUTPUTS / "sim2_population_w1.pdf", metadata={"CreationDate": None})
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
    print(f"Simulation 2 outputs: {OUTPUTS.resolve()}")


if __name__ == "__main__":
    main()
