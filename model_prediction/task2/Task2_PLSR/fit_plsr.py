"""PLS regression; run all three tasks by default or pass --task."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parents[1]))
from task2.task2_cv import (FULL, KEY, TARGET, data_for, metric_rows, metrics,
                      oof_predictions, save, selected_tasks, task_argument)

from task2.model_reporting import write_task_summary


def fit(x, y, components):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    z = (x - mean) / scale
    residual = y - y.mean()
    weights, loadings, response = [], [], []
    for _ in range(components):
        w = z.T @ residual
        w /= np.linalg.norm(w)
        t = z @ w
        p = z.T @ t / (t @ t)
        q = residual @ t / (t @ t)
        weights.append(w)
        loadings.append(p)
        response.append(q)
        z = z - np.outer(t, p)
        residual = residual - t * q
    w = np.column_stack(weights)
    slopes = (w @ np.linalg.solve(np.array(loadings) @ w, response)) / scale
    intercept = y.mean() - mean @ slopes
    if components == x.shape[1]:
        ols = np.linalg.lstsq(np.column_stack((np.ones(len(y)), x)), y, rcond=None)[0]
        assert np.allclose(np.r_[intercept, slopes], ols)
    return intercept, slopes


def fit_variant(train, valid, columns):
    def predict_split(a, b, k):
        intercept, weights = fit(a[columns].to_numpy(float), a[TARGET].to_numpy(float), k)
        return intercept + b[columns].to_numpy(float) @ weights

    tuning, candidates = [], []
    for k in range(1, len(columns) + 1):
        pred = oof_predictions(train, lambda a, b: predict_split(a, b, k))
        cv = metrics(train[TARGET], pred)
        tuning.append(dict(components=k, **cv))
        candidates.append((cv["RMSE"], k, pred))
    _, k, oof = min(candidates, key=lambda item: item[0])
    intercept, weights = fit(train[columns].to_numpy(float), train[TARGET].to_numpy(float), k)
    model = dict(components=k, intercept=intercept, **dict(zip(columns, weights)))
    return oof, intercept + valid[columns].to_numpy(float) @ weights, model, tuning


def run_task(task):
    train, valid = data_for(task)
    folder = DEST / ("pooled_10fold" if task == "pooled" else task)
    folder.mkdir(exist_ok=True)
    tuning, parameters, scores, compact = [], [], [], []
    context = ["quotes"] if task == "pooled" else []
    for name, cols in [("with_heart", FULL + context)]:
        train[name], valid[name], model, grid = fit_variant(train, valid, cols)
        parameters.append(dict(model=name, **model))
        tuning.extend(dict(model=name, **row) for row in grid)
        rows = metric_rows(train, valid, task, name)
        scores.extend(dict(components=model["components"], **row) for row in rows)
        compact.append(dict(task=task, model=name, components=model["components"],
                            cv_RMSE=metrics(train[TARGET], train[name])["RMSE"], **metrics(valid[TARGET], valid[name])))
    for filename, frame in [("training_cv_predictions", train), ("validation_predictions", valid),
                            ("comparison", pd.DataFrame(scores)), ("coefficients", pd.DataFrame(parameters)),
                            ("component_selection", pd.DataFrame(tuning))]:
        save(folder / f"{filename}.csv", frame)
    if task != "pooled":
        save(DEST / f"{task}_validation_predictions.csv", valid[KEY + [TARGET, "with_heart"]])
        for filename, frame in [("comparison", pd.DataFrame(compact)), ("coefficients", pd.DataFrame(parameters)),
                                ("training_cv", pd.DataFrame(tuning))]:
            path = DEST / f"{filename}.csv"
            frame["task"] = task
            if path.exists():
                old = pd.read_csv(path)
                frame = pd.concat([old[old.task.ne(task)], frame], ignore_index=True)
            save(path, frame.sort_values("task", kind="stable"))
    print(pd.DataFrame(compact).to_string(index=False))


def run(selection="all"):
    for task in selected_tasks(selection):
        run_task(task)
    write_task_summary(2)


if __name__ == "__main__":
    run(task_argument())
