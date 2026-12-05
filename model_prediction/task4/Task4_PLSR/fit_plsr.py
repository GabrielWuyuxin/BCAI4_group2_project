"""Fit Task 4 PLSR with exploration heart rate and pupil size."""

from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parents[1]))
from task2.Task2_PLSR.fit_plsr import fit_variant
from task2.task2_cv import (BASE, FULL as HEART_FEATURES, KEY, TARGET, data_for as heart_data,
                      metric_rows, metrics, save, selected_tasks, task_argument)
from task3.task3_cv import data_for as pupil_data

PUPIL_FEATURES = ["historical_pupilsize", "current_pupilsize"]
FULL = HEART_FEATURES + PUPIL_FEATURES
JOIN = ["task"] + KEY
MODEL = "with_heart_pupil"
BASELINE = "without_heart"
ARCHIVE = DEST.parent / "reference/task2_plsr_baseline_predictions.zip"


def merge_modalities(heart, pupil):
    shared = BASE + [TARGET, "quotes"] + (["fold"] if "fold" in heart else [])
    merged = heart.merge(pupil[JOIN + shared + PUPIL_FEATURES], on=JOIN,
                         suffixes=("", "_pupil"), validate="one_to_one")
    np.testing.assert_allclose(merged[shared], merged[[f"{col}_pupil" for col in shared]])
    assert set(merged.trueID) == set(heart.trueID)
    return merged[[*heart.columns, *PUPIL_FEATURES]]


def add_baseline(frame, archive, task_folder, filename):
    shared = BASE + [TARGET, "quotes"] + (["fold"] if "fold" in frame else [])
    with archive.open(f"output/Task2_PLSR/{task_folder}/{filename}.csv") as file:
        baseline = pd.read_csv(file, usecols=JOIN + shared + [BASELINE])
    merged = frame.merge(baseline, on=JOIN, how="left", suffixes=("", "_baseline"),
                         validate="one_to_one")
    np.testing.assert_allclose(merged[shared], merged[[f"{col}_baseline" for col in shared]])
    assert np.isfinite(merged[BASELINE]).all()
    return merged[[*frame.columns, BASELINE]]


def run_task(task, archive):
    train, valid = [merge_modalities(heart, pupil)
                    for heart, pupil in zip(heart_data(task), pupil_data(task))]
    task_folder = "pooled_10fold" if task == "pooled" else task
    folder = DEST / task_folder
    folder.mkdir(exist_ok=True)
    columns = FULL + (["quotes"] if task == "pooled" else [])
    train[MODEL], valid[MODEL], model, tuning = fit_variant(train, valid, columns)
    train = add_baseline(train, archive, task_folder, "training_cv_predictions")
    valid = add_baseline(valid, archive, task_folder, "validation_predictions")

    scores = metric_rows(train, valid, task, MODEL) + metric_rows(train, valid, task, BASELINE)
    for filename, frame in [
        ("training_cv_predictions", train),
        ("validation_predictions", valid),
        ("comparison", pd.DataFrame(scores)),
        ("coefficients", pd.DataFrame([dict(model=MODEL, **model)])),
        ("component_selection", pd.DataFrame(tuning).assign(model=MODEL)),
    ]:
        save(folder / f"{filename}.csv", frame)

    summary = dict(task=task, target=TARGET, model="PLSR", with_heart=True, with_pupil=True,
                   components=model["components"], cv_folds=train.fold.nunique(),
                   train_people=train.trueID.nunique(), train_cycles=len(train),
                   validation_people=valid.trueID.nunique(), validation_cycles=len(valid))
    for stage, frame in [("cv", train), ("validation", valid)]:
        fitted = metrics(frame[TARGET], frame[MODEL])
        reference = metrics(frame[TARGET], frame[BASELINE])
        summary.update({f"{stage}_{metric}": value for metric, value in fitted.items()})
        summary.update({f"baseline_{stage}_{metric}": value for metric, value in reference.items()})
        summary[f"delta_{stage}_RMSE"] = fitted["RMSE"] - reference["RMSE"]
    return summary


def run(selection="all"):
    with ZipFile(ARCHIVE) as archive:
        summary = pd.DataFrame([run_task(task, archive) for task in selected_tasks(selection)])
    summary_path = DEST / "Task4_10fold_summary.csv"
    if selection != "all" and summary_path.exists():
        old = pd.read_csv(summary_path)
        summary = pd.concat([old[~old.task.isin(summary.task)], summary], ignore_index=True)
    save(summary_path, summary.sort_values("task", kind="stable"))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run(task_argument())
