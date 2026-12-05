"""Simple quadratic regression for first-screen performance and the original Paintings SB target."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from task2.task2_cv import BASE, data_for, metrics, metric_rows, oof_predictions, save, selected_tasks, task_argument
from task2.Task2_PLSR.fit_plsr import fit as fit_pls
from task2.model_reporting import write_task_summary


def coefficients(frame, cols, target, components):
    x, y = frame[cols].to_numpy(float), frame[target].to_numpy(float)
    if components is not None:
        return fit_pls(x, y, components)
    design = np.column_stack([np.ones(len(x)), x])
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    assert rank == design.shape[1]
    return coef[0], coef[1:]


def run_task(task, target):
    train, valid = data_for(task, target)
    dest = OUT if target == "SB" else OUT / "performance" / task
    dest.mkdir(exist_ok=True, parents=True)
    for frame in (train, valid):
        frame["current_heartrate_sq"] = frame.current_heartrate.pow(2)
    base = BASE + (["quotes"] if task == "pooled" else [])
    specs = [("Quadratic regression", base + ["current_heartrate", "current_heartrate_sq"], [None])]
    if target == "SB":
        specs.append(("PLSR", base + ["current_heartrate"], [1, 2]))
    scores, tuning, fitted = [], [], []
    for name, cols, candidates in specs:
        predictions = []
        for k in candidates:
            def predict_fold(a, b):
                intercept, slopes = coefficients(a, cols, target, k)
                return intercept + b[cols].to_numpy(float) @ slopes
            oof = oof_predictions(train, predict_fold)
            cv = metrics(train[target], oof)
            predictions.append((cv["RMSE"], k, oof))
            tuning.append(dict(model=name, components=k, **cv))
        _, k, train[name] = min(predictions, key=lambda item: item[0])
        intercept, slopes = coefficients(train, cols, target, k)
        valid[name] = intercept + valid[cols].to_numpy(float) @ slopes
        fitted.append(dict(model=name, intercept=intercept, **dict(zip(cols, slopes))))
        scores.extend(dict(components=k, **row) for row in metric_rows(train, valid, task, name, target))
    for filename, frame in [("comparison", pd.DataFrame(scores)), ("training_cv", pd.DataFrame(tuning)),
                            ("coefficients", pd.DataFrame(fitted)), ("training_cv_predictions", train),
                            ("validation_predictions", valid)]:
        save(dest / f"{filename}.csv", frame)
    print(task, target)
    print(pd.DataFrame(scores).query("model == 'Quadratic regression' and task == @task").to_string(index=False))


if __name__ == "__main__":
    for task in selected_tasks(task_argument()):
        run_task(task, "performance")
        if task == "Paintings":
            run_task(task, "SB")

    write_task_summary(2)
