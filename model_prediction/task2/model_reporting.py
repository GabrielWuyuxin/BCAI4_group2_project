"""Summary tables for active physiological models; no baseline fitting."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def write_task_summary(number):
    task_root = ROOT / f"task{number}"
    rows = []
    for task in ['Paintings', 'Quotes', 'pooled']:
        pls_folder = task_root / f'Task{number}_PLSR' / ('pooled_10fold' if task == 'pooled' else task)
        specs = [('PLSR', pls_folder / 'comparison.csv', 'with_heart' if number == 2 else 'with_pupil', 'evaluation', 'performance')]
        if number == 2:
            mlp_folder = task_root / 'Task2_MLP_pooled_10fold'
            if task != 'pooled':
                mlp_folder /= task
            specs.extend([
                ('MLP', mlp_folder / 'comparison.csv', 'mlp_with_heart', 'stage', 'performance'),
                ('Quadratic', task_root / 'Paintings_SB_prediction/performance' / task / 'comparison.csv',
                 'Quadratic regression', 'evaluation', 'performance')])
            if task == 'Paintings':
                specs.append(('Quadratic', task_root / 'Paintings_SB_prediction/comparison.csv',
                              'Quadratic regression', 'evaluation', 'SB'))
        for model, file, name, stage, target in specs:
            if not file.exists():
                continue
            d = pd.read_csv(file)
            d = d[d.task.eq(task) & d.model.eq(name)].set_index(stage)
            if d.empty:
                continue
            cv, val = d.loc['grouped_10fold'], d.loc['validation']
            rows.append(dict(task=task, target=target, model=model,
                             **{'with_heart' if number == 2 else 'with_pupil': True},
                             train_people=int(cv.people), train_cycles=int(cv.cycles),
                             validation_people=int(val.people), validation_cycles=int(val.cycles), cv_folds=10,
                             **{'cv_' + k: cv[k] for k in ['RMSE', 'MAE', 'R2']},
                             **{'validation_' + k: val[k] for k in ['RMSE', 'MAE', 'R2']}))
    pd.DataFrame(rows).to_csv(task_root / f'Task{number}_10fold_summary.csv', index=False,
                              encoding='utf-8-sig', float_format='%.15g')
