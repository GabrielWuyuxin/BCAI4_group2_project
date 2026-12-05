"""Task 1 baseline: historical performance + its square + existing controls."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parents[1]))
from task1.task1_cv import (FEATURES, TARGET, data_for, metric_rows, metrics, oof_predictions,
                      save, selected_tasks, task_argument)
from task1.task1_reporting import write_summary


def fit(frame, columns):
    x = frame[columns].to_numpy(float)
    design = np.column_stack([np.ones(len(x)), x])
    coef, _, rank, _ = np.linalg.lstsq(design, frame[TARGET].to_numpy(float), rcond=None)
    assert rank == design.shape[1]
    return coef


def predict(frame, columns, coef):
    return coef[0] + frame[columns].to_numpy(float) @ coef[1:]


def run_task(task):
    train, valid = data_for(task)
    columns = FEATURES + (['quotes'] if task == 'pooled' else [])
    train['prediction'] = oof_predictions(train, lambda a, b: predict(b, columns, fit(a, columns)))
    coef = fit(train, columns)
    valid['prediction'] = predict(valid, columns, coef)
    folder = DEST / task
    folder.mkdir(exist_ok=True)
    scores = pd.DataFrame(metric_rows(train, valid, task, 'prediction'))
    scores['model'] = 'QR'
    for name, frame in [('training_cv_predictions', train), ('validation_predictions', valid),
                        ('comparison', scores), ('coefficients', pd.DataFrame([dict(model='QR', intercept=coef[0], **dict(zip(columns, coef[1:])))]))]:
        save(folder / f'{name}.csv', frame)
    print(task, dict(cv_RMSE=metrics(train[TARGET], train.prediction)['RMSE'], **metrics(valid[TARGET], valid.prediction)))


if __name__ == '__main__':
    for task in selected_tasks(task_argument()):
        run_task(task)
    write_summary()
