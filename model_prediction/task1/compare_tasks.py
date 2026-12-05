"""Compare saved Task 1 predictions with Task 2/3 on identical rows; no fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from task1.task1_cv import KEY, TARGET, metrics, save
JOIN = ['task'] + KEY


def physiological_models(task):
    sub = 'pooled_10fold' if task == 'pooled' else task
    mlp = ROOT.parent / 'task2' / 'Task2_MLP_pooled_10fold'
    if task != 'pooled':
        mlp /= task
    return [
        ('Task2', 'PLSR', ROOT.parent / 'task2' / 'Task2_PLSR' / sub, 'training_cv_predictions.csv', 'with_heart'),
        ('Task2', 'QR', ROOT.parent / 'task2' / 'Paintings_SB_prediction/performance' / task, 'training_cv_predictions.csv', 'Quadratic regression'),
        ('Task2', 'MLP', mlp, 'grouped_10fold_predictions.csv', 'mlp_with_heart'),
        ('Task3', 'PLSR', ROOT.parent / 'task3' / 'Task3_PLSR' / sub, 'training_cv_predictions.csv', 'with_pupil')]


def pair(baseline, other, prediction):
    left_cols = JOIN + [TARGET, 'historical_performance', 'risk', 'post_rest', 'quotes', 'prediction']
    right_cols = JOIN + [TARGET, 'historical_performance', 'risk', 'post_rest', 'quotes', prediction]
    if 'fold' in baseline and 'fold' in other:
        left_cols += ['fold']
        right_cols += ['fold']
    d = other[right_cols].merge(baseline[left_cols], on=JOIN, validate='one_to_one',
                                how='left', suffixes=('_physiology', '_task1'), indicator=True)
    assert d['_merge'].eq('both').all(), 'Task 1 predictions missing for physiological rows; rerun Task 1.'
    for column in [TARGET, 'historical_performance', 'risk', 'post_rest', 'quotes']:
        assert np.allclose(d[column + '_physiology'], d[column + '_task1'])
    if 'fold_task1' in d:
        assert d.fold_task1.eq(d.fold_physiology).all()
    result = d[JOIN].copy()
    result[TARGET] = d[TARGET + '_task1']
    result['task1_prediction'] = d.prediction
    result['physiology_prediction'] = d[prediction]
    if 'fold_task1' in d:
        result['fold'] = d.fold_task1
    return result


def compare_baseline(baseline_model):
    dest = ROOT / 'Task1_comparisons'
    if baseline_model != 'QR':
        dest /= baseline_model
    dest.mkdir(exist_ok=True, parents=True)
    rows, common_scores = [], []
    for task in ['Paintings', 'Quotes', 'pooled']:
        bfolder = ROOT / ('Task1_Quadratic' if baseline_model == 'QR' else 'Task1_PLSR') / task
        bases = {stage: pd.read_csv(bfolder / filename) for stage, filename in [
            ('cv', 'training_cv_predictions.csv'), ('validation', 'validation_predictions.csv')]}
        aligned = {'cv': [], 'validation': []}
        for number, model, folder, cv_file, prediction in physiological_models(task):
            record = dict(task=task, target=TARGET, baseline=f'Task1_{baseline_model}', compared_task=number, compared_model=model,
                          task1_training_cycles=len(bases['cv']), task1_validation_cycles=len(bases['validation']))
            for stage, file in [('cv', cv_file), ('validation', 'validation_predictions.csv')]:
                other = pd.read_csv(folder / file)
                paired = pair(bases[stage], other, prediction)
                aligned[stage].append((number, model, paired))
                save(dest / f'{task}_{number}_{model}_{stage}_paired_predictions.csv', paired)
                record[stage + '_paired_cycles'] = len(paired)
                record[stage + '_paired_people'] = paired.trueID.nunique()
                base_score = metrics(paired[TARGET], paired.task1_prediction)
                score = metrics(paired[TARGET], paired.physiology_prediction)
                for k in ['RMSE', 'MAE', 'R2']:
                    record[f'task1_{stage}_{k}'] = base_score[k]
                    record[f'physiology_{stage}_{k}'] = score[k]
                    record[f'delta_{stage}_{k}'] = score[k] - base_score[k]
            rows.append(record)
        # One shared row set for viewing all Task 1/2/3 models side by side.
        for stage, entries in aligned.items():
            shared = entries[0][2][JOIN].copy()
            for _, _, frame in entries[1:]:
                shared = shared.merge(frame[JOIN], on=JOIN, validate='one_to_one')
            for number, model, frame in entries:
                matched = shared.merge(frame, on=JOIN, validate='one_to_one')
                if number == 'Task2' and model == 'PLSR':
                    common_scores.append(dict(task=task, evaluation=stage, model=f'Task1_{baseline_model}', people=matched.trueID.nunique(),
                                              cycles=len(matched), **metrics(matched[TARGET], matched.task1_prediction)))
                common_scores.append(dict(task=task, evaluation=stage, model=f'{number}_{model}', people=matched.trueID.nunique(),
                                          cycles=len(matched), **metrics(matched[TARGET], matched.physiology_prediction)))
    save(ROOT / f'Task1_{baseline_model}_vs_Task2_Task3.csv', pd.DataFrame(rows))
    return pd.DataFrame(rows), pd.DataFrame(common_scores)


def run():
    reports, common = [], []
    for model, folder in [('QR', 'Task1_Quadratic'), ('PLSR', 'Task1_PLSR')]:
        if all((ROOT / folder / task / 'validation_predictions.csv').exists()
               for task in ['Paintings', 'Quotes', 'pooled']):
            report, scores = compare_baseline(model)
            reports.append(report)
            common.append(scores)
    summary = pd.concat(reports, ignore_index=True)
    common = pd.concat(common, ignore_index=True).drop_duplicates()
    assert not common.duplicated(['task', 'evaluation', 'model']).any()
    save(ROOT / 'Task1_vs_Task2_Task3.csv', summary)
    save(ROOT / 'Task1_comparisons/common_sample_metrics.csv', common)
    print(common.query("evaluation == 'validation'").to_string(index=False))


if __name__ == '__main__':
    run()
