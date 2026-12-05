"""Task 1 PLSR: behavioural history and controls only; all three tasks by default."""
from pathlib import Path
import sys
import pandas as pd

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parents[1]))
from task1.task1_cv import data_for, metric_rows, metrics, save, selected_tasks, task_argument
from task1.task1_reporting import write_summary
# Import the existing PLS fitter only. Its Task 2 runner is never invoked.
from task2.Task2_PLSR.fit_plsr import fit_variant

FEATURES = ['historical_performance', 'risk', 'post_rest']


def run_task(task):
    train, valid = data_for(task)
    train = train.drop(columns='historical_performance_sq')
    valid = valid.drop(columns='historical_performance_sq')
    columns = FEATURES + (['quotes'] if task == 'pooled' else [])
    train['prediction'], valid['prediction'], model, grid = fit_variant(train, valid, columns)
    folder = DEST / task
    folder.mkdir(exist_ok=True)
    scores = pd.DataFrame(metric_rows(train, valid, task, 'prediction'))
    scores['model'] = 'PLSR'
    scores['components'] = model['components']
    for name, frame in [('training_cv_predictions', train), ('validation_predictions', valid),
                        ('comparison', scores), ('coefficients', pd.DataFrame([dict(model='PLSR', **model)])),
                        ('component_selection', pd.DataFrame(grid))]:
        save(folder / f'{name}.csv', frame)
    print(task, dict(components=model['components'], cv_RMSE=metrics(train.performance, train.prediction)['RMSE'],
                     **metrics(valid.performance, valid.prediction)))


if __name__ == '__main__':
    for task in selected_tasks(task_argument()):
        run_task(task)
    write_summary()
