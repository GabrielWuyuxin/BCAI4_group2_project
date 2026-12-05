"""Summarize all existing Task 1 fits without training or overwriting other models."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def write_summary():
    rows = []
    for model, folder in [('QR', 'Task1_Quadratic'), ('PLSR', 'Task1_PLSR')]:
        for task in ['Paintings', 'Quotes', 'pooled']:
            path = ROOT / folder / task / 'comparison.csv'
            if not path.exists():
                continue
            d = pd.read_csv(path)
            d = d[d.task.eq(task)].set_index('evaluation')
            cv, val = d.loc['grouped_10fold'], d.loc['validation']
            rows.append(dict(task=task, target='performance', model=model,
                             train_people=int(cv.people), train_cycles=int(cv.cycles),
                             validation_people=int(val.people), validation_cycles=int(val.cycles), cv_folds=10,
                             components=int(cv.components) if 'components' in cv else None,
                             **{'cv_' + k: cv[k] for k in ['RMSE', 'MAE', 'R2']},
                             **{'validation_' + k: val[k] for k in ['RMSE', 'MAE', 'R2']}))
    pd.DataFrame(rows).to_csv(ROOT / 'Task1_10fold_summary.csv', index=False,
                              encoding='utf-8-sig', float_format='%.15g')
