"""Export final model features, targets, participant splits and grouped CV folds.

Uses the same sample builders as model training; never trains a model.
"""
from pathlib import Path
import argparse
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'model_prediction'))
from data_preprocessing.task1_cv import data_for as behaviour_data, FEATURES as QR1
from data_preprocessing.task2_cv import data_for as heart_data, FULL as HEART, BASE, KEY
from data_preprocessing.task3_cv import data_for as pupil_data, FULL as PUPIL
from task4.Task4_PLSR.fit_plsr import merge_modalities, FULL as JOINT

def export(destination):
    entries = []
    def write(task_number, model, condition, frames, features, target='performance'):
        for stage, frame in zip(('train', 'validation'), frames):
            columns = list(dict.fromkeys(['task', *KEY, 'quotes', *features, target] + (['fold'] if stage == 'train' else [])))
            selected = frame[columns].copy()
            path = destination/f'task{task_number}'/model/f'{condition}_{stage}.csv'
            path.parent.mkdir(parents=True, exist_ok=True)
            selected.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.15g')
            entries.append(dict(file=path.relative_to(destination).as_posix(), task=task_number,
                                model=model, condition=condition, split=stage, target=target,
                                features=features, rows=len(selected), participants=selected.trueID.nunique()))
    for condition in ('Paintings', 'Quotes', 'pooled'):
        context = ['quotes'] if condition == 'pooled' else []
        b = behaviour_data(condition)
        h = heart_data(condition)
        p = pupil_data(condition)
        j = tuple(merge_modalities(a, c) for a, c in zip(h, p))
        write(1, 'PLSR', condition, b, BASE + context)
        write(1, 'Quadratic', condition, b, QR1 + context)
        write(2, 'PLSR', condition, h, HEART + context)
        write(2, 'MLP', condition, h, ['historical_performance', 'risk'] + context + ['post_rest', 'historical_heartrate', 'current_heartrate'])
        qr = tuple(frame.assign(current_heartrate_sq=frame.current_heartrate**2) for frame in h)
        write(2, 'Quadratic', condition, qr, BASE + context + ['current_heartrate', 'current_heartrate_sq'])
        write(3, 'PLSR', condition, p, PUPIL + context)
        write(4, 'PLSR', condition, j, JOINT + context)
    sb = tuple(frame.assign(current_heartrate_sq=frame.current_heartrate**2) for frame in heart_data('Paintings', 'SB'))
    write(2, 'SB_Quadratic', 'Paintings', sb, BASE + ['current_heartrate', 'current_heartrate_sq'], 'SB')
    write(2, 'SB_PLSR', 'Paintings', sb, BASE + ['current_heartrate'], 'SB')
    (destination/'dataset_manifest.json').write_text(json.dumps(entries, indent=2), encoding='utf-8')
    pd.DataFrame([{k:v for k,v in row.items() if k != 'features'} for row in entries]).to_csv(destination/'dataset_inventory.csv', index=False)
    print(f'Exported {len(entries)} model-ready train/validation tables.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data_preprocessing/processed_data')
    export(parser.parse_args().output_dir)
