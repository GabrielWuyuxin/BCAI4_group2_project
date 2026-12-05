"""Verify packaged inputs, saved model predictions, CV/validation scores and folds.

Does not retrain or overwrite original model results. Writes audit summaries only.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from predict_saved import predict, model_folder
from data_preprocessing.model_data import metrics, KEY

def verify():
    manifest = json.loads((ROOT/'data_preprocessing/processed_data/dataset_manifest.json').read_text(encoding='utf-8'))
    records, fold_records = [], []
    for item in manifest:
        task, label, condition, stage = [item[k] for k in ('task', 'model', 'condition', 'split')]
        model = label.removeprefix('SB_')
        target = item['target']
        folder = model_folder(task, model, condition, target)
        filename = ('grouped_10fold_predictions.csv' if model == 'MLP' else 'training_cv_predictions.csv') if stage == 'train' else 'validation_predictions.csv'
        saved = pd.read_csv(folder/filename)
        data = pd.read_csv(ROOT/'data_preprocessing/processed_data'/item['file'])
        assert len(data) == len(saved)
        assert not data.duplicated(['task', *KEY]).any()
        for column in data:
            if pd.api.types.is_numeric_dtype(data[column]):
                np.testing.assert_allclose(data[column], saved[column], atol=1e-10, rtol=1e-12)
            else:
                assert data[column].tolist() == saved[column].tolist(), (item['file'], column)
        if target == 'SB':
            prediction_column = 'PLSR' if model == 'PLSR' else 'Quadratic regression'
        elif task == 1:
            prediction_column = 'prediction'
        elif model == 'MLP':
            prediction_column = 'mlp_with_heart'
        elif model == 'Quadratic':
            prediction_column = 'Quadratic regression'
        else:
            prediction_column = {2:'with_heart', 3:'with_pupil', 4:'with_heart_pupil'}[task]
        assert np.isfinite(saved[prediction_column]).all()
        score = metrics(saved[target], saved[prediction_column])
        comparison = pd.read_csv(folder/'comparison.csv')
        eval_col = 'stage' if model == 'MLP' else 'evaluation'
        eval_value = 'grouped_10fold' if stage == 'train' else 'validation'
        name = ('PLSR' if model == 'PLSR' else 'QR') if task == 1 else prediction_column
        row = comparison[comparison.task.eq(condition) & comparison[eval_col].eq(eval_value) & comparison.model.eq(name)]
        assert len(row) == 1, (folder, stage, name)
        np.testing.assert_allclose(row[['RMSE','MAE','R2']].iloc[0], list(score.values()), atol=1e-10, rtol=1e-12)
        # Check all condition-specific scores of pooled models as well.
        if condition == 'pooled':
            for part, subset in saved.groupby('task'):
                part_row = comparison[comparison.task.eq(part) & comparison[eval_col].eq(eval_value) & comparison.model.eq(name)]
                assert len(part_row) == 1
                np.testing.assert_allclose(part_row[['RMSE','MAE','R2']].iloc[0],
                                           list(metrics(subset[target], subset[prediction_column]).values()), atol=1e-10, rtol=1e-12)
        if stage == 'validation':
            prediction = predict(data, task, model, condition, target)
            np.testing.assert_allclose(prediction, saved[prediction_column], atol=1e-9, rtol=1e-12)
            train_item = next(x for x in manifest if x['task'] == task and x['model'] == label and x['condition'] == condition and x['split'] == 'train')
            train = pd.read_csv(ROOT/'data_preprocessing/processed_data'/train_item['file'])
            assert set(train.trueID).isdisjoint(data.trueID)
        else:
            assert data.groupby('trueID').fold.nunique().eq(1).all()
            assert set(data.fold) == set(range(1,11))
            for fold, subset in saved.groupby('fold'):
                fold_records.append(dict(task_number=task, model=label, condition=condition, target=target,
                                         fold=int(fold), cycles=len(subset), people=subset.trueID.nunique(),
                                         **metrics(subset[target], subset[prediction_column])))
        records.append(dict(task_number=task, model=label, condition=condition, target=target,
                            evaluation=eval_value, cycles=len(data), people=data.trueID.nunique(),
                            **score, inputs_verified=True, saved_model_verified=stage == 'validation'))
    scores = pd.DataFrame(records)
    folds = pd.DataFrame(fold_records)
    for task in range(1,5):
        scores[scores.task_number.eq(task)].to_csv(HERE/f'task{task}/verified_metrics.csv', index=False)
        folds[folds.task_number.eq(task)].to_csv(HERE/f'task{task}/cv_fold_metrics.csv', index=False)
        summary_file = HERE/f'task{task}/Task{task}_10fold_summary.csv'
        if task == 4:
            summary_file = HERE/'task4/Task4_PLSR/Task4_10fold_summary.csv'
        summary = pd.read_csv(summary_file)
        for row in summary.to_dict('records'):
            model = {'QR':'Quadratic'}.get(row['model'], row['model'])
            if row['target'] == 'SB':
                model = 'SB_' + model
            matched = scores[scores.task_number.eq(task) & scores.model.eq(model) & scores.condition.eq(row['task'])]
            assert len(matched) == 2
            for stage, prefix in [('grouped_10fold', 'cv'), ('validation', 'validation')]:
                checked = matched[matched.evaluation.eq(stage)].iloc[0]
                np.testing.assert_allclose([row[f'{prefix}_{m}'] for m in ('RMSE','MAE','R2')],
                                           checked[['RMSE','MAE','R2']].to_numpy(float), atol=1e-10, rtol=1e-12)
    report = dict(status='passed', model_train_validation_tables=len(records),
                  saved_models_verified=sum(r['saved_model_verified'] for r in records),
                  per_fold_metric_rows=len(fold_records),
                  checks=['Inputs/targets/folds equal preserved prediction tables',
                          'No participant overlaps between training and validation',
                          'Ten participant-grouped folds per training set',
                          'Saved linear coefficients and MLP weights reproduce validation predictions',
                          'CV/validation RMSE, MAE and R2 reproduce comparison and task summary tables',
                          'Pooled condition-specific comparison metrics reproduce saved predictions'],
                  note='Fold metrics are recomputed from saved out-of-fold predictions, without model refitting.')
    (ROOT/'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    verify()
