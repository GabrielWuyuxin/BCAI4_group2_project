# BCAI: Correlation Analysis and Predictive Modelling

This repository contains the code, processed datasets, fitted model parameters, and numerical results used in the final report.

The analyses cover six within-person correlations and four prediction tasks using behavioural history, exploration heart rate, and exploration pupil size.

## Repository Structure

| Directory | Contents |
| --- | --- |
| `data/` | Original raw data |
| `correlation/` | Six within-person correlation scripts, individual PDF figures, and numerical statistics |
| `data_preprocessing/` | Scripts for data conversion, cycle alignment, feature construction, and participant splitting |
| `data_preprocessing/processed_data/` | Intermediate source tables, correlation data, participant assignments, and model-ready training and validation sets |
| `model_prediction/task1/` | Behaviour-only PLSR and quadratic regression |
| `model_prediction/task2/` | Heart-rate PLSR, quadratic regression, and a single-hidden-layer neural network |
| `model_prediction/task3/` | Pupil-size PLSR |
| `model_prediction/task4/` | Combined heart-rate and pupil-size PLSR |

## Correlation Analysis

The six report analyses use **409 cycles from 36 Paintings participants**.

For each association, both variables are centered within participants by subtracting their respective participant means. Slope tests use participant-clustered CR1 standard errors and a two-sided t distribution with 35 degrees of freedom. Reported P values are unadjusted for multiple comparisons.

| Panel | Script | Association |
| --- | --- | --- |
| a | `01_reward_heart.R` | Prior mean reward → Exploration heart rate |
| b | `02_heart_performance.R` | Exploration heart rate → Next-screen performance |
| c | `03_heart_pupil.R` | Exploration heart rate → Exploration pupil size |
| d | `04_reward_pupil.R` | Prior mean reward → Exploration pupil size |
| e | `05_pupil_performance.R` | Exploration pupil size → Next-screen performance |
| f | `06_heart_SB.R` | Exploration heart rate → Next-screen SB |

All files are stored directly in `correlation/`. Each analysis has an R entry point, an individual 11 pt PDF, and a statistics CSV. Shared calculations are implemented in `within_person.R`.

## Prediction Models

| Task | Model | Inputs |
| --- | --- | --- |
| 1 | PLSR | Historical performance, risk, and post-rest indicator |
| 1 | Quadratic regression | Task 1 inputs plus historical performance squared |
| 2 | PLSR | Historical performance, historical and current exploration heart rate, risk, and post-rest indicator |
| 2 | Quadratic regression | Historical performance, current exploration heart rate and its square, risk, and post-rest indicator |
| 2 | MLP | Historical performance, historical and current exploration heart rate, risk, and post-rest indicator |
| 3 | PLSR | Historical performance, historical and current exploration pupil size, risk, and post-rest indicator |
| 4 | PLSR | Historical performance, historical and current exploration heart rate and pupil size, risk, and post-rest indicator |

Separate Paintings, Quotes, and pooled models are provided. Pooled models additionally include a task indicator.

The simple regression models are **quadratic regressions**. The MLP has one hidden layer with four tanh units. Task 2 also retains the original supplementary Paintings SB analysis.

## Data Preparation and Evaluation

The prediction target is performance on the first decision screen following the current exploration phase:

```text
decision_round = 2 × cycle − 1
```

Historical performance averages all completed behavioural screens preceding the current cycle and continues across the rest period. The post-rest indicator equals 1 during the second half.

The fixed training–validation split is participant-based, using seed **20261120**. Approximately 20% of participants in each condition are assigned to validation, rounding the participant count upward. Training uses ten participant-grouped cross-validation folds generated with seed **20261126**.

Participants never overlap between training and validation, and all observations from a training participant remain in the same fold. Sample counts differ across tasks because each model applies its own required-variable availability rules.

PLSR component counts are selected by minimum out-of-fold RMSE. Component selection and reported CV performance use the same folds; this is **non-nested cross-validation**. Learned standardization is fitted within each training fold.

## Saved Models and Results

Each task includes:

- Cross-validation and validation RMSE, MAE, and R².
- Observation-level out-of-fold and validation predictions.
- Fitted coefficients or neural-network parameters.
- Component-selection or tuning results where applicable.
- `verified_metrics.csv`, containing checked aggregate metrics.
- `cv_fold_metrics.csv`, containing metrics for each individual fold.

The main summary files are:

```text
model_prediction/task1/Task1_10fold_summary.csv
model_prediction/task2/Task2_10fold_summary.csv
model_prediction/task3/Task3_10fold_summary.csv
model_prediction/task4/Task4_PLSR/Task4_10fold_summary.csv
```

Aggregate CV metrics are calculated from all out-of-fold predictions together, rather than by averaging the ten fold-level metrics.

Regression models are fully specified by the intercepts and original-scale coefficients in `coefficients.csv`. MLP models are stored in `models.json`, including scaling parameters, weights, and biases.

Task 1 includes matched-sample comparisons with Tasks 2 and 3. Task 4 retains the historical `without_heart` reference predictions used in its original analysis; these are distinct from the current independent Task 1 model.

## Installation

The original model environment used Python 3.12, NumPy 2.3.1, pandas 2.3.1, and scikit-learn 1.9.0. Correlation scripts use base R and were checked with R 4.4.1.

Run commands from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the Analyses

### Rebuild processed data

Processed datasets are already included. To regenerate them from the raw Excel files:

```bash
python -B data_preprocessing/export_raw_tables.py
python -B data_preprocessing/prepare_correlation.py
python -B data_preprocessing/split_participants.py
python -B data_preprocessing/prepare_model_data.py
```

The processed-data manifest lists the predictors, target, sample size, and participant count for each dataset. Training tables include a `fold` column; validation tables do not.

### Run a correlation analysis

```bash
Rscript correlation/01_reward_heart.R --check-only
```

Omit `--check-only` to regenerate the corresponding PDF. The other five scripts follow the same pattern.

### Train the models

```bash
python -B model_prediction/task1/Task1_Quadratic/fit_quadratic.py
python -B model_prediction/task1/Task1_PLSR/fit_plsr.py
python -B model_prediction/task2/Paintings_SB_prediction/fit_quadratic.py
python -B model_prediction/task2/Task2_PLSR/fit_plsr.py
python -B model_prediction/task2/Task2_MLP_pooled_10fold/fit_mlp.py
python -B model_prediction/task3/Task3_PLSR/fit_plsr.py
python -B model_prediction/task4/Task4_PLSR/fit_plsr.py
```

Each entry point accepts `--task paintings`, `--task quotes`, or `--task pooled`. By default, all three conditions are run. Training updates the corresponding saved results.

### Predict with a saved model

```bash
python -B model_prediction/predict_saved.py --task 2 --model MLP --condition Paintings --input data_preprocessing/processed_data/task2/MLP/Paintings_validation.csv --output predictions_example.csv
```

Supported model names are `PLSR`, `Quadratic`, and `MLP`, subject to availability for the selected task.

### Verify the packaged results

```bash
python -B model_prediction/verify_results.py
```

Verification checks model inputs, participant separation, fold assignments, saved-model predictions, and reported metrics without retraining.

`verification.json` records the package checks. `file_manifest.json` records file provenance and SHA-256 hashes. Original raw data and the six previously exported individual PDFs are preserved unchanged.
