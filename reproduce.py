"""Run the studies or redraw their figures from saved numerical results."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve()


def study_output(folder):
    if "DOWNSTREAM_BUILD" in os.environ:
        return BUILD / folder.relative_to(ROOT)
    if folder.parent.name == "Experiments":
        return folder
    return folder / ("outputs" if folder.parent.name == "Simulations" else "build")


def invoke(script, *args):
    folder = script.parent
    env = dict(os.environ, DOWNSTREAM_BUILD=str(study_output(folder)), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=folder, env=env, check=True)


def collect_figure(folder):
    output = study_output(folder)
    if folder.parent.name == "Experiments":
        output = output / "outputs"
    figure, = output.glob("*.pdf")
    dest = BUILD / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    shutil.copy2(figure, dest / figure.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["figures", "simulations", "applications", "data"])
    parser.add_argument("--sim", type=int, nargs="+", choices=range(1, 6),
                        help="Limit runs or figures to these simulations")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--from-runs", action="store_true", help="Plot the results of local runs")
    args = parser.parse_args()

    if args.stage in ("simulations", "figures"):
        for number in args.sim or range(1, 6):
            folder = ROOT / "Simulations" / f"Simulation {number}"
            script = folder / f"simulation_{number}.py"
            if args.stage == "simulations":
                invoke(script, "--workers", str(args.workers))
            else:
                source = study_output(folder) if args.from_runs else folder / "outputs"
                invoke(script, "--figure-only", str(source))
                collect_figure(folder)

    if args.stage in ("applications", "data") or (args.stage == "figures" and not args.sim):
        for dataset in ("Housing", "NHANES"):
            folder = ROOT / "Experiments" / dataset
            script = folder / "run.py"
            if args.stage == "figures":
                invoke(script, "figure", *(["--from-runs"] if args.from_runs else []))
                collect_figure(folder)
            else:
                invoke(script, "all" if args.stage == "applications" else "data")


if __name__ == "__main__":
    main()
