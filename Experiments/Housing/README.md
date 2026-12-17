# California Housing
In this study, we estimate the association between median income and median house value, adjusting for latitude, longitude and median house age under synthetic data. The study contains the following files/folders:


```text
Housing/
├── code/       Generative models, regressions and their settings.
├── data/       One preparation script and the saved sample splits.
├── outputs/    The paper figure and three CSV files with the results.
├── README.md   This guide.
└── run.py      Runs the experiment or any individual step.
```



## Run the experiment

### Requirements

The 90 reporting runs use Python 3.12 on CPU. Open PowerShell in `Experiments/Housing/`. Complete step 1 once and start at step 2 on subsequent runs.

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
<summary>Redraw the figure from saved results</summary>

Run the following command to rebuild the PDF and `figure_data.csv` from the included [coefficient estimates](outputs/coefficients.csv). You can skip the remaining steps.

```powershell
.\.venv-cpu\Scripts\python.exe run.py figure
```

</details>

### 2. Run all 90 replications

The full run replaces the files in [`outputs/`](#outputs).

```powershell
.\.venv-cpu\Scripts\Activate.ps1
python run.py all
```

The script prepares the data and fits the models using the saved settings.

### 3. View the results

Open the [figure](outputs/housing_remedy_mse.pdf) or the [coefficient estimates for each replication](outputs/coefficients.csv).

<details>
<summary>Optional commands for individual steps</summary>

Activate the CPU environment as in step 2, then choose a command below.

| Task | Command |
| --- | --- |
| Download and prepare the data | `python run.py data` |
| Run one replication | `python run.py case --n 500 --rep 0` |
| Run only calibration for that replication | `python run.py case --n 500 --rep 0 --method calibrated` |
| Fit only the joint generator | `python run.py case --n 500 --rep 0 --only joint` |
| Repeat a parameter search | `python run.py tune boosting --n 500` |
| See all options | `python run.py --help` |

Choose `--n` from `500`, `2000` or `8000` and `--rep` from `0` through `29`. The [regressions table](#regressions) lists the five `--method` names.

Use `python run.py tune <search>` with a search name from the [Code](#code) tables below. Searches leave the saved settings unchanged.

Individual cases save their results in the corresponding `logs/` folders. If you ran all 90 cases separately, use `python run.py figure --from-runs` to collect the CSVs and draw the figure, then `python run.py tables` to check the diagnostic table.

</details>

<details>
<summary>GPU setup for optional parameter searches</summary>

The `joint_search`, `baseline_search` and `diffusion` searches require an NVIDIA GPU with a CUDA 12.8-compatible driver. Run the following in the same PowerShell session before repeating one of these searches.

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install `
    --extra-index-url https://download.pytorch.org/whl/cu128 `
    torch==2.11.0+cu128 numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 `
    pandas==3.1.0 joblib==1.6.0 threadpoolctl==3.7.0
$env:DOWNSTREAM_GPU_PYTHON = "$PWD\.venv-gpu\Scripts\python.exe"
```

</details>

## Data

```text
data/
├── prepare.py
└── splits/
    ├── diagnostic_indices.zip
    ├── housing_regression_pilot_rows.npy
    ├── housing_spline_reserves.json
    ├── splits.json.gz
    └── z_transform.json
```

[`prepare.py`](data/prepare.py) downloads California Housing, scales the covariates and creates the samples using the saved row indices.

`splits/local/` holds the downloaded data and prepared samples.

| File | Purpose |
| --- | --- |
| `diagnostic_indices.zip` | Row indices and partition seeds for the Wasserstein distance and copying checks. |
| `housing_regression_pilot_rows.npy` | Rows used to compare regression models in the pilot study. |
| `housing_spline_reserves.json` | Rows set aside for tuning the spline and GroupSort regressions. |
| `splits.json.gz` | Row indices for the development samples and all 90 reporting replications. |
| `z_transform.json` | Minimum and maximum values used to scale latitude, longitude and median house age. |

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

### Generative models

| Model or search | What the file does | What you can change |
| --- | --- | --- |
| Joint | [`joint.py`](code/generative_models/final_run/joint/joint.py) fits the joint diffusion model and generates the joint synthetic sample. | Network width (`HIDDEN_WIDTH`) and training length (`PUBLICATION_ADAM_UPDATES`). |
| Conditional (Remedy 1) | [`conditional.py`](code/generative_models/final_run/conditional/conditional.py) generates income and house value conditional on location and house age. | For each training size, edit `means` and `conditional` under `fit_settings.groups` in [`settings.json`](code/settings.json). |
| `joint_search` | [`select_joint.py`](code/generative_models/parameter_selection/joint/select_joint.py) compares joint diffusion models. | The widths and training lengths to try in `CANDIDATES`. |
| `boosting` | [`select_means.py`](code/generative_models/parameter_selection/conditional/means/select_means.py) tunes the boosted trees that estimate conditional means. | Learning rates and tree sizes under `boosting_grid` in [`settings.json`](code/settings.json). |
| `diffusion` | [`select_diffusion.py`](code/generative_models/parameter_selection/conditional/diffusion/select_diffusion.py) tunes the diffusion models for covariates and residuals. | Dropout rates, weight decay and training checkpoints in `size_grid()`. |

[`diagnostics.py`](code/generative_models/final_run/diagnostics/diagnostics.py) evaluates both generators. It includes the copying test from [Meehan et al.](https://github.com/casey-meehan/data-copying) and its license.

### Regressions

The baseline, calibration and both constrained regressions use the same joint synthetic sample. Remedy 1 uses the conditional sample. Each `--method` name is also a column in [`coefficients.csv`](outputs/coefficients.csv).

| Method or search | What the file does | What you can change |
| --- | --- | --- |
| `ordinary` (no remedy) | [`baseline.py`](code/regressions/final_run/baseline/baseline.py) estimates the income coefficient on the real and joint synthetic samples using cross-fitting. | The boosting settings in `FINAL_NUISANCE_SETTINGS` (Table S9) and the number of folds in `ordinary_coefficient()`. |
| `conditional` (Remedy 1) | [`baseline.py`](code/regressions/final_run/baseline/baseline.py) applies the same estimator to the conditional sample. | Use the [conditional generator settings](#generative-models) to change the sample. The regression shares `FINAL_NUISANCE_SETTINGS` with `ordinary`. |
| `calibrated` (Remedy 2) | [`calibration.py`](code/regressions/final_run/calibration/calibration.py) calibrates the joint sample before estimating the coefficient. | The adjustment to synthetic house values in `calibrated_coefficient()`. |
| `constrained_spline` (Remedy 3) | [`splines.py`](code/regressions/final_run/splines/splines.py) fits constrained splines for income and house value. | The number of intervals and slope bounds in each training size’s `spline` entry under `fit_settings.groups` in [`settings.json`](code/settings.json). |
| `constrained_nn` (Remedy 3) | [`groupsort.py`](code/regressions/final_run/groupsort/groupsort.py) fits constrained GroupSort neural networks for income and house value. | Network width and depth under `fit_settings.groupsort` in [`settings.json`](code/settings.json). Edit `STOP_RULE` in the script for early stopping. |
| `baseline_search` | [`select_baseline.py`](code/regressions/parameter_selection/baseline/select_baseline.py) compares boosted trees and neural networks for the baseline regression. | The candidate tree models in `GB` and neural networks in `NN`. |
| `spline_search` | [`select_splines.py`](code/regressions/parameter_selection/splines/select_splines.py) compares spline fits on held-out observations. | The interval counts and slope multipliers tested in `splines()`. |
| `groupsort_search` | [`select_groupsort.py`](code/regressions/parameter_selection/groupsort/select_groupsort.py) tunes the GroupSort networks. | Candidate architectures and training settings under `groupsort_architecture_grid` and `groupsort_candidates_grid` in [`settings.json`](code/settings.json). |

[`summary.py`](code/regressions/final_run/summary/summary.py) collects the replication estimates and diagnostics, draws the figure and checks the appendix table.

## Outputs

```text
outputs/
├── appendix_diagnostics.csv
├── coefficients.csv
├── figure_data.csv
└── housing_remedy_mse.pdf
```

| File | Contents |
| --- | --- |
| [`appendix_diagnostics.csv`](outputs/appendix_diagnostics.csv) | Losses, Wasserstein distances and copying diagnostics by generator and training size. |
| [`coefficients.csv`](outputs/coefficients.csv) | One row per replication with the real estimate (`beta_real`), five synthetic estimates and the joint generator’s held-out Wasserstein distance. |
| [`figure_data.csv`](outputs/figure_data.csv) | Means, standard errors and 95% confidence intervals for each plotted point. |
| [`housing_remedy_mse.pdf`](outputs/housing_remedy_mse.pdf) | The paper figure. The left panel compares coefficient error across methods. The right panel shows the joint generator’s held-out Wasserstein distance. |

Each training size (500, 2,000 and 8,000) has 30 replications. Each synthetic sample is 20 times the training size.

The true coefficient is unknown. Each point in the left panel averages the squared difference between the synthetic estimate and `beta_real` over 30 replications.
