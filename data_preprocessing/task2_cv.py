"""Shared samples and participant folds for the current Task 2 models."""
import argparse
import json

import numpy as np
import pandas as pd

from data_preprocessing.model_data import KEY, SOURCE, SPLITS, TARGET, FEATURES, continuous_cycles, metrics, save

TASKS = ("Paintings", "Quotes", "pooled")
BASE = ["historical_performance", "risk", "post_rest"]
FULL = FEATURES + ["post_rest"]


def task_argument():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str.lower, choices=["all", "paintings", "quotes", "pooled"], default="all")
    return parser.parse_args().task


def selected_tasks(selection):
    return [task for task in TASKS if selection.lower() in ("all", task.lower())]


def data_for(task, target=TARGET):
    roster = json.loads(SPLITS.read_text(encoding="utf-8"))["splits"]
    rng = np.random.default_rng(20261126)
    mapping, train, valid = {}, [], []
    for part in TASKS[:2]:
        ids = roster[part]
        shuffled = rng.permutation(sorted(ids["train"]))
        offset = len(mapping)
        mapping.update({sid: (offset + i) % 10 + 1 for i, sid in enumerate(shuffled)})
        if task not in ("pooled", part):
            continue
        d = continuous_cycles(ids["train"] + ids["validation"], part)
        required = FULL
        if target == "SB":
            assert part == "Paintings"
            b = pd.read_csv(SOURCE / "PaintingsBehaviour.csv", header=1)
            b = b.rename(columns={"true ID": "trueID", "round": "decision_round"})
            d = d.merge(b[["trueID", "decision_round", "SB"]], on=["trueID", "decision_round"],
                        how="left", validate="one_to_one")
            assert d.SB.between(2, 6).all()
            required = BASE + ["current_heartrate"]
        d = d[KEY + required + [target]].dropna().assign(task=part, quotes=int(part == "Quotes"))
        for bucket, split in [(train, "train"), (valid, "validation")]:
            subset = d[d.trueID.isin(ids[split])]
            assert set(subset.trueID) == set(ids[split])
            bucket.append(subset)
    train, valid = pd.concat(train, ignore_index=True), pd.concat(valid, ignore_index=True)
    train["fold"] = train.trueID.map(mapping)
    assert train.fold.notna().all() and set(train.fold) == set(range(1, 11))
    assert set(train.trueID).isdisjoint(valid.trueID)
    assert not train.duplicated(KEY).any() and not valid.duplicated(KEY).any()
    return train, valid


def oof_predictions(train, predictor):
    pred = np.full(len(train), np.nan)
    for fold in range(1, 11):
        held = train.fold.eq(fold)
        pred[held] = predictor(train[~held], train[held])
    assert np.isfinite(pred).all()
    return pred


def metric_rows(train, valid, task, model, target=TARGET):
    rows = []
    for stage, frame in [("grouped_10fold", train), ("validation", valid)]:
        parts = [(task, frame)]
        if task == "pooled":
            parts.extend(frame.groupby("task"))
        for label, d in parts:
            rows.append(dict(model=model, evaluation=stage, task=label, people=d.trueID.nunique(),
                             cycles=len(d), **metrics(d[target], d[model])))
    return rows
