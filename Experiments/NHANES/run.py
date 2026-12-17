"""Run the NHANES study, one case, or one parameter search."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import subprocess
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "data/splits"
WORK = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT)).resolve()
LOCAL_DATA = WORK / "data/splits/local"
RESULTS = WORK / "outputs"
VERIFY = os.environ.get("DOWNSTREAM_VERIFY", "0") == "1"
GPU = os.environ.get("DOWNSTREAM_GPU_PYTHON", sys.executable)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "code"))
for name in (
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np

GROUPS = (1, 2)
# Zero-based indices. The two pilot replications are excluded from Table S18's reporting set.
PILOT_REPS = range(2)
CPU_REPS = (30, 31)
REPORT_REPS = range(2, 32)
SIZES = (500, 2000, 8000)
METHODS = ("ordinary", "conditional", "calibrated", "constrained_spline", "constrained_nn")
SEARCHES = (
    "pilot",
    "joint_search",
    "boosting",
    "diffusion",
    "baseline_search",
    "spline_search",
    "groupsort_search",
)
SCRIPTS = {
    "pilot": "code/generative_models/parameter_selection/conditional/pilot/select_pilot.py",
    "data": "data/prepare.py",
    "joint": "code/generative_models/final_run/joint/joint.py",
    "conditional": "code/generative_models/final_run/conditional/conditional.py",
    "diagnostics": "code/generative_models/final_run/diagnostics/diagnostics.py",
    "joint_search": "code/generative_models/parameter_selection/joint/select_joint.py",
    "boosting": "code/generative_models/parameter_selection/conditional/means/select_means.py",
    "diffusion": "code/generative_models/parameter_selection/conditional/diffusion/select_diffusion.py",
    "baseline": "code/regressions/final_run/baseline/baseline.py",
    "calibration": "code/regressions/final_run/calibration/calibration.py",
    "splines": "code/regressions/final_run/splines/splines.py",
    "groupsort": "code/regressions/final_run/groupsort/groupsort.py",
    "summary": "code/regressions/final_run/summary/summary.py",
    "baseline_search": "code/regressions/parameter_selection/baseline/select_baseline.py",
    "spline_search": "code/regressions/parameter_selection/splines/select_splines.py",
    "groupsort_search": "code/regressions/parameter_selection/groupsort/select_groupsort.py",
}


def module(name):
    path = Path(SCRIPTS[name]).with_suffix("")
    parts = path.parts
    if parts[0] == "code":
        parts = parts[1:]
    return importlib.import_module(".".join(parts))


def logs(name):
    path = WORK / Path(SCRIPTS[name]).parent / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def archive(name):
    return ROOT / Path(SCRIPTS[name]).parent / "logs/archive"


def archived(name, zipname, suffix):
    with zipfile.ZipFile(archive(name) / (zipname + ".zip")) as z:
        (path,) = [p for p in z.namelist() if p.endswith("/" + suffix)]
        return json.loads(z.read(path))


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


@lru_cache(None)
def _settings():
    return read(ROOT / "code" / "settings.json")


def settings(key):
    return _settings()[key]


def case_key(g, n, r):
    return f"g{g}_n{n}_r{r}"


def data_file(g, n, r):
    return LOCAL_DATA / ("final_" + case_key(g, n, r) + ".npz")


def prepare():
    module("data").raw_data()


def development(g, split):
    """Partition the construction reserve for the baseline and constrained regressions."""
    with np.load(LOCAL_DATA / "cohort.npz") as cohort:
        order = np.random.default_rng(ncseed(80, split)).permutation(cohort["construction"])
        values = module("data").values
        return values(cohort, order[:3000], g - 1), values(cohort, order[3000:], g - 1)


def seed(*parts):
    return int(np.random.SeedSequence([2026112254, *parts]).generate_state(1)[0] % (2**31 - 1))


def ncseed(*parts):
    return int(
        np.random.SeedSequence([2026110207, *map(int, parts)]).generate_state(1)[0]
        % (2**31 - 1)
    )


def run_gpu(name, stage, *values):
    subprocess.run(
        [GPU, str(ROOT / "run.py"), "worker", name, stage, *map(str, values)], check=True
    )


def worker(name, stage, *values):
    args = list(map(int, values))
    if name == "conditional":
        module(name).generate(stage, *args)
    elif name == "groupsort":
        module(name).groupsort(*args, "cuda")
    elif name == "diffusion":
        module(name).gpu_fit(stage, *args)
    elif name == "pilot":
        module(name).worker(stage, *args)
    else:
        raise ValueError(name)


def tune(name, groups, sizes):
    """Reproduce searches separately. They never overwrite the paper settings."""
    if (
        not (LOCAL_DATA / "cohort.npz").exists()
        or any(
            not (LOCAL_DATA / f"dev_g{g}_n{n}_s{s}.npz").exists()
            for g in groups
            for n in sizes
            for s in range(3)
        )
        or (
            name == "pilot"
            and any(
                not data_file(g, n, r).exists() for g in GROUPS for n in SIZES for r in PILOT_REPS
            )
        )
    ):
        prepare()
    search = module(name)
    if name == "pilot":
        search.run_all()
        return
    for g in groups:
        if name == "baseline_search":
            search.baseline(g)
        elif name == "spline_search":
            search.splines(g)
        elif name == "groupsort_search":
            search.groupsort(g)
            search.stopping(g)
        else:
            for n in sizes:
                if name == "boosting":
                    search.boosting(g, n)
                elif name == "joint_search":
                    search.joint_nhanes(g, n)
                elif name == "diffusion":
                    search.search(g, n, GPU)


def analyze(g, n, r, methods):
    """Use the paired real estimate for both BMI and waist circumference."""
    key = case_key(g, n, r)
    config = settings("fit_settings")["groups"][f"g{g}_n{n}"]
    params = config["nuisance"]
    coefficient = module("baseline").coefficient
    fold_seed = ncseed(311, r, n, 20 * n)
    with np.load(data_file(g, n, r)) as a:
        target = coefficient(a["train"], params, ncseed(300, r, n))[0]
    if VERIFY:
        expected = read(archive("conditional") / "analysis_manifest.json")[key]["target_beta"]
        np.testing.assert_allclose(target, expected, atol=1e-12, rtol=1e-12)

    def save(name, method, beta):
        if VERIFY:
            with (archive("summary") / "coefficients.csv").open(newline="") as stream:
                (reference,) = [
                    json.loads(row["estimate"])
                    for row in csv.DictReader(stream)
                    if int(row["outcome"]) == g - 1
                    and int(row["n"]) == n
                    and int(row["replication"]) == r
                    and row["method"] == method
                    and int(row["m"]) == 20 * n
                ]
            np.testing.assert_allclose(beta, reference, atol=1e-10, rtol=1e-9)
        write(
            logs(name) / key / (method + ".json"),
            dict(
                group=g,
                n=n,
                replication=r,
                method=method,
                target=target.tolist(),
                estimate=beta.tolist(),
            ),
        )

    if set(methods) - {"conditional"}:
        with np.load(logs("joint") / key / "joint.npz") as joint:
            matrix = joint["release"]
            if "ordinary" in methods:
                save("baseline", "ordinary", coefficient(matrix, params, fold_seed)[0])
            if "calibrated" in methods:
                save(
                    "calibration",
                    "calibrated",
                    module("calibration").calibrated_coefficient(
                        joint,
                        matrix,
                        params,
                        ncseed(313, r, n, 20 * n),
                        fold_seed,
                        target,
                        logs("calibration") / key,
                    ),
                )
            if "constrained_spline" in methods:
                save(
                    "splines",
                    "constrained_spline",
                    module("splines").spline_coefficient(matrix, params, fold_seed, config),
                )
            if "constrained_nn" in methods:
                pred = module("groupsort").fit_groupsort(g, n, r, fold_seed, matrix)
                save(
                    "groupsort",
                    "constrained_nn",
                    coefficient(matrix, params, fold_seed, pred)[0],
                )
    if "conditional" in methods:
        release = np.load(logs("conditional") / key / "conditional.npz")["release"]
        save(
            "baseline",
            "conditional",
            coefficient(release, params, settings("fit_seeds")[key]["analysis_seed"])[0],
        )


def generate(name, g, n, r):
    module(name).fit_case(g, n, r)


def case(g, n, r, methods=METHODS, only=None):
    import torch

    torch.set_num_threads(1)
    if r in CPU_REPS:
        from threadpoolctl import threadpool_limits

        torch.set_num_interop_threads(1)
        with threadpool_limits(limits=1):
            return run_case(g, n, r, methods, only)
    return run_case(g, n, r, methods, only)


def run_case(g, n, r, methods, only):
    if not data_file(g, n, r).exists():
        prepare()
    if only in ("joint", "conditional"):
        generate(only, g, n, r)
        return
    if only == "diagnostics":
        for family in ("joint_ddpm", "conditional"):
            module("diagnostics").transport(g, n, r, family)
        return
    families = []
    if set(methods) - {"conditional"}:
        families.append("joint")
    if "conditional" in methods:
        families.append("conditional")
    for family in families:
        release = logs(family) / case_key(g, n, r) / (family + ".npz")
        if not only or not release.exists():
            generate(family, g, n, r)
    analyze(g, n, r, methods)
    if not only:
        for family in families:
            module("diagnostics").transport(
                g, n, r, "joint_ddpm" if family == "joint" else family
            )
    print(f"NHANES group={g}, n={n}, replication={r}: {', '.join(methods)}")


def component(name):
    """Allow each leaf script to be run from any directory."""
    if name in SEARCHES:
        main(["tune", name, *sys.argv[1:]])
    elif name == "data":
        main([name, *sys.argv[1:]])
    elif name == "summary":
        main(sys.argv[1:] or ["figure"])
    else:
        main(["case", "--only", name, *sys.argv[1:]])


def record(kind):
    import hashlib
    import platform
    from importlib import metadata

    import torch
    from threadpoolctl import threadpool_info

    packages = ["numpy", "scipy", "torch", "scikit-learn", "pandas", "joblib", "threadpoolctl"]
    if kind == "cpu":
        packages.extend(
            [
                "POT",
                "numba",
                "llvmlite",
                "psutil",
                "matplotlib",
                "pillow",
                "fonttools",
                "kiwisolver",
                "contourpy",
            ]
        )
    builds = {}
    for path in (Path(sys.prefix) / "conda-meta").glob("*.json"):
        data = json.loads(path.read_bytes())
        builds[data["name"]] = data
    distributions = {}
    for name in packages:
        d = metadata.distribution(name)
        installer = (d.read_text("INSTALLER") or "").strip()
        info = dict(version=d.version, installer=installer)
        build = builds.get(name.lower())
        if installer == "conda" and build and build["version"] == d.version:
            info.update(
                build=build["build"], artifact=build.get("url"), sha256=build.get("sha256")
            )
        distributions[name] = info
    libraries = []
    for lib in threadpool_info():
        file = Path(lib["filepath"])
        with file.open("rb") as f:
            libraries.append(
                dict(
                    library=file.name,
                    api=lib["internal_api"],
                    version=lib["version"],
                    sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                )
            )
    return dict(
        python=sys.version,
        platform=platform.platform(),
        machine=platform.machine(),
        torch_runtime=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        distributions=distributions,
        libraries=libraries,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "data",
            "download",
            "preprocess",
            "case",
            "all",
            "collect",
            "figure",
            "tables",
            "tune",
            "environment",
        ],
    )
    parser.add_argument("search", nargs="?", choices=SEARCHES)
    parser.add_argument("--n", type=int, choices=SIZES)
    parser.add_argument("--rep", type=int, choices=REPORT_REPS)
    parser.add_argument(
        "--group",
        type=int,
        choices=GROUPS,
        help="1 for HDL cholesterol, 2 for systolic blood pressure",
    )
    parser.add_argument(
        "--from-runs",
        action="store_true",
        help="Collect the 180 completed cases before reporting",
    )
    parser.add_argument(
        "--only",
        choices=[
            "joint",
            "conditional",
            "baseline",
            "calibration",
            "splines",
            "groupsort",
            "diagnostics",
        ],
    )
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--cuda", action="store_true", help="Report the GPU environment")
    args = parser.parse_args(argv)
    groups = [args.group] if args.group else GROUPS
    sizes = [args.n] if args.n else SIZES
    if args.stage == "download":
        module("data").download()
    elif args.stage in ("data", "preprocess"):
        prepare()
    elif args.stage == "environment":
        report = record("cuda" if args.cuda else "cpu")
        write(
            logs("summary") / "environment" / ("cuda.json" if args.cuda else "cpu.json"), report
        )
        print(json.dumps(report, indent=2))
    elif args.stage == "tune":
        if not args.search:
            parser.error("Specify a parameter search.")
        if args.search == "pilot" and (args.n or args.group):
            parser.error("The conditional pilot compares both outcomes at all three sizes.")
        tune(args.search, groups, sizes)
    elif args.stage in ("figure", "tables", "collect"):
        report = module("summary")
        if args.from_runs or args.stage == "collect":
            report.collect()
        if args.stage == "figure":
            report.figure()
        if args.stage == "tables":
            report.check_table()
    else:
        if args.only and args.method:
            parser.error("Choose one of --method and --only.")
        methods = {
            "baseline": ("ordinary", "conditional"),
            "calibration": ("calibrated",),
            "splines": ("constrained_spline",),
            "groupsort": ("constrained_nn",),
        }.get(args.only, METHODS)
        if args.method:
            methods = (args.method,)
        if args.stage == "case":
            rep = args.rep if args.rep is not None else REPORT_REPS.start
            case(groups[0], args.n or 500, rep, methods, args.only)
            return
        if args.only:
            parser.error("Use --only with case.")
        reps = REPORT_REPS if args.rep is None else [args.rep]
        for g in groups:
            for n in sizes:
                for r in reps:
                    cmd = [
                        sys.executable,
                        str(ROOT / "run.py"),
                        "case",
                        "--group",
                        str(g),
                        "--n",
                        str(n),
                        "--rep",
                        str(r),
                    ]
                    if args.method:
                        cmd += ["--method", args.method]
                    subprocess.run(cmd, check=True)
        if not args.group and not args.n and args.rep is None and not args.method:
            report = module("summary")
            report.collect()
            report.figure()
            report.check_table()


if __name__ == "__main__":
    sys.modules["run"] = sys.modules[__name__]
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    else:
        main()
