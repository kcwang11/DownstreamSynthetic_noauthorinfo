# Simulations

Each simulation generates its own data and saves the numerical results (CSV) and figure (PDF) in its `outputs/` folder.

| Simulation | Topic | Paper |
| --- | --- | --- |
| [Simulation 1](<Simulation 1/>) | Why distributional accuracy alone is insufficient | [Figure 1](<Simulation 1/outputs/sim1_failure.pdf>) |
| [Simulation 2](<Simulation 2/>) | How smoothness affects coefficient accuracy | [Figure 2](<Simulation 2/outputs/sim2_population_w1.pdf>) |
| [Simulation 3](<Simulation 3/>) | Remedy 1 — Conditional generation | [Figure 3](<Simulation 3/outputs/sim3_population_error.pdf>) |
| [Simulation 4](<Simulation 4/>) | Remedy 2 — Calibration | [Figure 4](<Simulation 4/outputs/sim4_calibration_three_panels.pdf>) |
| [Simulation 5](<Simulation 5/>) | Remedy 3 — Constrained regression | [Figure 5](<Simulation 5/outputs/sim5_combined_bound.pdf>) |

## Running the simulations

From `Simulations/`, use Python 3.12 to install the packages for all five simulations.

```sh
python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0 numba==0.65.0 threadpoolctl==3.5.0
```

Run any simulation independently by choosing its script. For example, to run Simulation 1, use

```sh
python "Simulation 1/simulation_1.py"
```

To redraw the figure from the saved CSVs, add `--figure-only`. To run all five simulations, use `python ../reproduce.py simulations`.
