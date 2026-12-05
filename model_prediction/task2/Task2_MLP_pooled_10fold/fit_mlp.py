"""Evaluate a fixed single-hidden-layer regressor using the saved pooled PLSR folds."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from task2.task2_cv import data_for, metric_rows, oof_predictions, selected_tasks, task_argument
from task2.model_reporting import write_task_summary

HEART = ["historical_heartrate", "current_heartrate"]


def fit_predict(train, test, cols):
    scaler = StandardScaler().fit(train[cols])
    x = scaler.transform(train[cols])
    y = train.performance.to_numpy()
    mean, sd = y.mean(), y.std()
    models = []
    for seed in (17, 73, 2026):
        net = MLPRegressor(hidden_layer_sizes=(4,), activation="tanh", solver="lbfgs",
                           alpha=5, tol=1e-7, max_iter=2000, random_state=seed)
        net.fit(x, (y - mean) / sd)
        models.append(net)
    best = min(models, key=lambda net: net.loss_)
    pred = mean + sd * best.predict(scaler.transform(test[cols]))
    spec = dict(features=cols, x_mean=scaler.mean_.tolist(), x_scale=scaler.scale_.tolist(),
                y_mean=mean, y_scale=sd, activation="tanh", seed=best.random_state,
                weights=[w.tolist() for w in best.coefs_], biases=[b.tolist() for b in best.intercepts_])
    return pred, spec


def run_task(task):
    train, val = data_for(task)
    dest = OUT if task == "pooled" else OUT / task
    dest.mkdir(exist_ok=True)
    context = ["quotes"] if task == "pooled" else []
    base = ["historical_performance", "risk"] + context + ["post_rest"]
    specs, scores = {}, []
    for name, columns in [("with_heart", base + HEART)]:
        model = "mlp_" + name
        train[model] = oof_predictions(train, lambda a, b: fit_predict(a, b, columns)[0])
        val[model], specs[model] = fit_predict(train, val, columns)
        scores.extend(metric_rows(train, val, task, model))
    for stage, frame in [("grouped_10fold", train), ("validation", val)]:
        frame.to_csv(dest / f"{stage}_predictions.csv", index=False)
    summary = pd.DataFrame(scores).rename(columns={"evaluation": "stage"})
    summary.to_csv(dest / "comparison.csv", index=False)
    (dest / "models.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    print(summary[summary.model.eq("mlp_with_heart") & summary.task.eq(task)].to_string(index=False))


if __name__ == "__main__":
    for task in selected_tasks(task_argument()):
        run_task(task)

    write_task_summary(2)
