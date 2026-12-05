"""Behaviour-only Task 1 samples; same participant roster and folds as Task 2/3."""
import json
import numpy as np
import pandas as pd
from data_preprocessing.task2_cv import (KEY, SOURCE, SPLITS, TARGET, TASKS, task_argument, selected_tasks,
                      oof_predictions, metric_rows, metrics, save)

FEATURES = ['historical_performance', 'historical_performance_sq', 'risk', 'post_rest']


def data_for(task):
    roster = json.loads(SPLITS.read_text(encoding='utf-8'))['splits']
    rng = np.random.default_rng(20261126)
    mapping, train, valid = {}, [], []
    for part in TASKS[:2]:
        ids = roster[part]
        shuffled = rng.permutation(sorted(ids['train']))
        offset = len(mapping)
        mapping.update({sid: (offset + i) % 10 + 1 for i, sid in enumerate(shuffled)})
        if task not in ('pooled', part):
            continue
        # No physiological table is read or used to select Task 1 samples.
        b = pd.read_csv(SOURCE / f'{part}Behaviour.csv', header=int(part == 'Paintings'))
        b.rename(columns={'true ID': 'trueID', 'TrueID': 'trueID'}, inplace=True)
        b = b[b.trueID.isin(ids['train'] + ids['validation'])].sort_values(['trueID', 'round']).copy()
        assert not b.duplicated(['trueID', 'round']).any()
        assert np.isfinite(b[['performance', 'risk', 'half', 'round']]).all().all()
        b['cycle'] = (b['round'] + 1) // 2
        groups = b.groupby(['trueID', 'cycle'], sort=True)
        assert groups.half.nunique().eq(1).all() and groups.risk.nunique().eq(1).all()
        d = groups.agg(half=('half', 'first'), decision_round=('round', 'first'),
                       risk=('risk', 'first'), performance=('performance', 'first'),
                       cycle_score=('performance', 'mean'), screens=('performance', 'count')).reset_index()
        assert d.decision_round.eq(2 * d.cycle - 1).all()
        assert d.half.isin([1, 2]).all()
        completed = d.cycle_score * d.screens
        count = d.groupby('trueID').screens.cumsum() - d.screens
        d['historical_performance'] = (completed.groupby(d.trueID).cumsum() - completed) / count.where(count > 0)
        d['historical_performance_sq'] = d.historical_performance ** 2
        d['post_rest'] = d.half.eq(2).astype(int)
        d = d[KEY + FEATURES + [TARGET]].dropna().assign(task=part, quotes=int(part == 'Quotes'))
        for bucket, split in [(train, 'train'), (valid, 'validation')]:
            subset = d[d.trueID.isin(ids[split])]
            assert set(subset.trueID) == set(ids[split])
            bucket.append(subset)
    train, valid = pd.concat(train, ignore_index=True), pd.concat(valid, ignore_index=True)
    train['fold'] = train.trueID.map(mapping)
    assert set(train.fold) == set(range(1, 11))
    assert set(train.trueID).isdisjoint(valid.trueID)
    assert not train.duplicated(KEY).any() and not valid.duplicated(KEY).any()
    return train, valid
