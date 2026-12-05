"""Predict directly with saved coefficients or one-hidden-layer network weights."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def model_folder(task, model, condition, target='performance'):
    if task == 2 and target == 'SB':
        if condition != 'Paintings' or model == 'MLP':
            raise ValueError('SB fits exist only for Paintings PLSR/Quadratic.')
        return ROOT/'task2/Paintings_SB_prediction'
    if model == 'MLP':
        if task != 2:
            raise ValueError('MLP is available only for Task 2.')
        base = ROOT/'task2/Task2_MLP_pooled_10fold'
        return base if condition == 'pooled' else base/condition
    if model == 'Quadratic':
        if task not in (1, 2):
            raise ValueError('Quadratic is available only for Tasks 1 and 2.')
        return (ROOT/'task1/Task1_Quadratic'/condition if task == 1 else
                ROOT/'task2/Paintings_SB_prediction/performance'/condition)
    folder = 'pooled_10fold' if task > 1 and condition == 'pooled' else condition
    return ROOT/f'task{task}/Task{task}_PLSR'/folder

def predict(frame, task, model, condition, target='performance'):
    folder = model_folder(task, model, condition, target)
    data = frame.copy()
    for name in ('historical_performance', 'current_heartrate'):
        if name in data:
            data[name + '_sq'] = data[name]**2
    if model == 'MLP':
        spec = json.loads((folder/'models.json').read_text(encoding='utf-8'))['mlp_with_heart']
        x = (data[spec['features']].to_numpy(float) - spec['x_mean']) / spec['x_scale']
        hidden = np.tanh(x @ np.asarray(spec['weights'][0]) + np.asarray(spec['biases'][0]))
        output = hidden @ np.asarray(spec['weights'][1]) + np.asarray(spec['biases'][1])
        return spec['y_mean'] + spec['y_scale'] * output.ravel()
    coefficients = pd.read_csv(folder/'coefficients.csv')
    if target == 'SB':
        coefficients = coefficients[coefficients.model.eq('PLSR' if model == 'PLSR' else 'Quadratic regression')]
    assert len(coefficients) == 1
    spec = coefficients.iloc[0].dropna()
    features = [c for c in spec.index if c not in ('model', 'components', 'intercept', 'task')]
    return float(spec['intercept']) + data[features].to_numpy(float) @ spec[features].to_numpy(float)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=int, choices=[1,2,3,4], required=True)
    parser.add_argument('--model', choices=['PLSR', 'Quadratic', 'MLP'], required=True)
    parser.add_argument('--condition', choices=['Paintings', 'Quotes', 'pooled'], required=True)
    parser.add_argument('--target', choices=['performance', 'SB'], default='performance')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Use a separate output file to preserve the input.')
    frame = pd.read_csv(args.input)
    frame['prediction_saved_model'] = predict(frame, args.task, args.model, args.condition, args.target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
