# NHANES

We use synthetic data to estimate the associations of BMI and waist circumference with two outcomes, HDL cholesterol (group 1) and systolic blood pressure (group 2).

```text
NHANES/
├── code/       Generative models, regressions and their settings.
├── data/       One preparation script and the saved sample splits.
├── outputs/    The paper figure and three CSV files with the results.
├── README.md   This guide.
└── run.py      Runs the experiment or any individual step.
```

## Run the experiment

### Requirements

You’ll need Python 3.12 and, for the full experiment, an NVIDIA GPU with a CUDA 12.8-compatible driver.

Open PowerShell in `Experiments/NHANES/`. Complete steps 1 and 2 once. For each subsequent run, start at step 3.

### 1. Set up the CPU environment

```powershell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install `
    numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0 `
    numba==0.65.0 threadpoolctl==3.5.0 POT==0.9.7.post1 torch==2.4.1 `
    scikit-learn==1.6.1 pandas==2.2.3 llvmlite==0.47.0 fonttools==4.55.3 `
    pillow==11.1.0 contourpy==1.3.1 kiwisolver==1.4.8 psutil==5.9.0
```

<details>
<summary>Optional shortcut for redrawing the figure without a GPU</summary>

Run the following command to rebuild the PDF and `figure_data.csv` from the included [coefficient estimates](outputs/coefficients.csv). You can skip the remaining steps.

```powershell
.\.venv-cpu\Scripts\python.exe run.py figure
```

</details>

### 2. Set up the GPU for model fitting

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install `
    --extra-index-url https://download.pytorch.org/whl/cu128 `
    torch==2.11.0+cu128 numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 `
    pandas==3.1.0 joblib==1.6.0 threadpoolctl==3.7.0
```

### 3. Run all 180 replications

The full run replaces the files in [`outputs/`](#outputs).

```powershell
.\.venv-cpu\Scripts\Activate.ps1
$env:DOWNSTREAM_GPU_PYTHON = "$PWD\.venv-gpu\Scripts\python.exe"
python run.py all
```

The script prepares the data and fits the models using the saved settings. The code counts from zero, so indices `2`–`31` correspond to replications 3–32 in Table S18. The last two run entirely on CPU.

### 4. View the results

Open the [figure](outputs/nhanes_remedy_mse.pdf) or the [coefficient estimates for each replication](outputs/coefficients.csv).

<details>
<summary>Optional commands for individual steps</summary>

To run a single step, use the first two lines of step 3, then choose a command below.

| Task | Command |
| --- | --- |
| Download and prepare the data | `python run.py data` |
| Run one HDL replication | `python run.py case --group 1 --n 500 --rep 2` |
| Run only calibration for that replication | `python run.py case --group 1 --n 500 --rep 2 --method calibrated` |
| Fit only the joint generator | `python run.py case --group 1 --n 500 --rep 2 --only joint` |
| Repeat a parameter search | `python run.py tune boosting --group 1 --n 500` |
| See all options | `python run.py --help` |

Use `--group 1` for HDL cholesterol or `--group 2` for systolic blood pressure. Choose `--n` from `500`, `2000` or `8000` and `--rep` from `2` through `31`. The [regressions table](#regressions) lists the five `--method` names.

Use `python run.py tune <search>` with a search name from the [Code](#code) tables below. Searches leave the saved settings unchanged. Run `python run.py tune pilot` without `--group` or `--n` to compare both outcomes at all three training sizes.

Individual cases save their results in the corresponding `logs/` folders. If you ran all 180 cases separately, use `python run.py figure --from-runs` to collect the CSVs and draw the figure, then `python run.py tables` to check the diagnostic table.

</details>

## Data

```text
data/
├── prepare.py
└── splits/
    ├── diagnostic_indices.zip
    ├── nhanes_holdouts.json.gz
    ├── nhanes_native_holdouts.json
    ├── nhanes_pilot_indices.zip
    └── splits.json.gz
```

[`prepare.py`](data/prepare.py) downloads the 2007–2018 NHANES data from the CDC, builds the 16,412-person cohort and creates the samples using the saved row indices.

`splits/local/` holds the downloaded files and prepared samples. The script reuses existing downloads.

| File | Purpose |
| --- | --- |
| `diagnostic_indices.zip` | Row indices and partition seeds for the Wasserstein distance and copying checks. |
| `nhanes_holdouts.json.gz` | Held-out row order for each outcome, training size and replication. |
| `nhanes_native_holdouts.json` | Original held-out row order for the joint model’s test loss. |
| `nhanes_pilot_indices.zip` | Row indices and partition seeds for the conditional pilot’s diagnostics. |
| `splits.json.gz` | Development row indices and separate lists of pilot and reporting replications. |

## Code

```text
code/
├── generative_models/
│   ├── parameter_selection/
│   │   ├── joint/
│   │   └── conditional/
│   └── final_run/
│       ├── joint/
│       ├── conditional/
│       └── diagnostics/
├── regressions/
│   ├── parameter_selection/
│   │   ├── baseline/
│   │   ├── splines/
│   │   └── groupsort/
│   └── final_run/
│       ├── baseline/
│       ├── calibration/
│       ├── splines/
│       ├── groupsort/
│       └── summary/
└── settings.json
```

Each script writes intermediate results to its own `logs/` folder.

- [`settings.json`](code/settings.json) stores fitting parameters, random seeds, search grids and expected diagnostic values.
- `parameter_selection/` contains the scripts for tuning each model.
- `final_run/` contains the scripts that produce the results reported in the paper.

In `fit_settings.groups`, each key identifies an outcome and training size. For example, `g1_n500` is the HDL group with 500 training observations.

### Generative models

| Model or search | What the file does | What you can change |
| --- | --- | --- |
| Joint | [`joint.py`](code/generative_models/final_run/joint/joint.py) fits the joint diffusion model and generates the joint synthetic sample. | Network width and learning rate in each group’s `joint.config` in [`settings.json`](code/settings.json). |
| Conditional (Remedy 1) | [`conditional.py`](code/generative_models/final_run/conditional/conditional.py) generates BMI, waist circumference and the outcome conditional on the survey covariates. | For each outcome and training size, edit `means` and `conditional` under `fit_settings.groups` in [`settings.json`](code/settings.json). |
| `joint_search` | [`select_joint.py`](code/generative_models/parameter_selection/joint/select_joint.py) compares joint diffusion models. | Model candidates and checkpoints in `joint_grid`, `joint_candidates` and `joint_checkpoints` in [`settings.json`](code/settings.json). |
| `boosting` | [`select_means.py`](code/generative_models/parameter_selection/conditional/means/select_means.py) tunes the boosted trees that estimate conditional means. | Learning rates and tree sizes under `boosting_grid` in [`settings.json`](code/settings.json). |
| `diffusion` | [`select_diffusion.py`](code/generative_models/parameter_selection/conditional/diffusion/select_diffusion.py) tunes the diffusion models for covariates and residuals. | Dropout rates, weight decay and training checkpoints in `size_grid()`. |
| `pilot` | [`select_pilot.py`](code/generative_models/parameter_selection/conditional/pilot/select_pilot.py) compares conditional generators for both outcomes using indices `0` and `1`, both excluded from the reported results. | Pilot configurations in `nhanes_pilot_settings` in [`settings.json`](code/settings.json) and training checkpoints in `UPDATES`. |

[`diagnostics.py`](code/generative_models/final_run/diagnostics/diagnostics.py) evaluates both generators. It includes the copying test from [Meehan et al.](https://github.com/casey-meehan/data-copying) and its license.

### Regressions

The baseline, calibration and both constrained regressions use the same joint synthetic sample. Remedy 1 uses the conditional sample. Each `--method` name prefixes a pair of columns ending in `_bmi` and `_waist` in [`coefficients.csv`](outputs/coefficients.csv).

| Method or search | What the file does | What you can change |
| --- | --- | --- |
| `ordinary` (no remedy) | [`baseline.py`](code/regressions/final_run/baseline/baseline.py) estimates the BMI and waist coefficients on the real and joint synthetic samples using cross-fitting. | Boosting parameters in each group’s `nuisance` entry in [`settings.json`](code/settings.json) and the fold count in `oof_means()`. |
| `conditional` (Remedy 1) | [`baseline.py`](code/regressions/final_run/baseline/baseline.py) applies the same estimator to the conditional sample. | Use the [conditional generator settings](#generative-models) to change the sample. The regression shares `nuisance` settings with `ordinary`. |
| `calibrated` (Remedy 2) | [`calibration.py`](code/regressions/final_run/calibration/calibration.py) calibrates the joint sample before estimating the coefficient. | The adjustment to the synthetic outcome in `calibrated_coefficient()`. |
| `constrained_spline` (Remedy 3) | [`splines.py`](code/regressions/final_run/splines/splines.py) fits constrained splines for BMI, waist circumference and the outcome. | The number of intervals and slope bounds in each group’s `spline` entry under `fit_settings.groups` in [`settings.json`](code/settings.json). |
| `constrained_nn` (Remedy 3) | [`groupsort.py`](code/regressions/final_run/groupsort/groupsort.py) fits constrained GroupSort neural networks for BMI, waist circumference and the outcome. | Network width and depth under `fit_settings.groupsort` in [`settings.json`](code/settings.json). Edit `STOP_RULE` in the script for early stopping. |
| `baseline_search` | [`select_baseline.py`](code/regressions/parameter_selection/baseline/select_baseline.py) compares boosted tree settings for the baseline regression. | The candidate tree settings in `baseline_grid` in [`settings.json`](code/settings.json). |
| `spline_search` | [`select_splines.py`](code/regressions/parameter_selection/splines/select_splines.py) compares spline fits on held-out observations. | The interval counts and slope multipliers tested in `splines()`. |
| `groupsort_search` | [`select_groupsort.py`](code/regressions/parameter_selection/groupsort/select_groupsort.py) tunes the GroupSort networks. | Candidate architectures and training settings under `groupsort_architecture_grid` and `groupsort_candidates_grid` in [`settings.json`](code/settings.json). |

[`summary.py`](code/regressions/final_run/summary/summary.py) collects the replication estimates and diagnostics, draws the figure and checks the appendix table.

## Outputs

```text
outputs/
├── appendix_diagnostics.csv
├── coefficients.csv
├── figure_data.csv
└── nhanes_remedy_mse.pdf
```

| File | Contents |
| --- | --- |
| [`appendix_diagnostics.csv`](outputs/appendix_diagnostics.csv) | Losses, Wasserstein distances and copying diagnostics by generator, outcome and training size. |
| [`coefficients.csv`](outputs/coefficients.csv) | One row per replication with the real estimates (`beta_real_bmi`, `beta_real_waist`), five pairs of synthetic estimates and the joint generator’s held-out Wasserstein distance. |
| [`figure_data.csv`](outputs/figure_data.csv) | Means, standard errors and 95% confidence intervals for each plotted point. |
| [`nhanes_remedy_mse.pdf`](outputs/nhanes_remedy_mse.pdf) | The top row shows HDL cholesterol and the bottom row shows systolic blood pressure. The left panels compare coefficient error across methods. The right panels show the joint generator’s held-out Wasserstein distance. |

Each outcome has 30 replications at each training size (500, 2,000 and 8,000). Each synthetic sample is 20 times the training size.

The true coefficients are unknown. For each replication, we average the squared differences between the synthetic and real estimates for BMI and waist circumference. Each point in the left panels averages that error over 30 replications.
