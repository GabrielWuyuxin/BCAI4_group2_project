"""Shared samples and participant folds for the current Task 3 models."""
import argparse
import json

import numpy as np
import pandas as pd

from data_preprocessing.model_data import KEY, SOURCE, SPLITS, TARGET, metrics, save

TASKS = ("Paintings", "Quotes", "pooled")
BASE = ["historical_performance", "risk", "post_rest"]
FULL = ["historical_performance", "historical_pupilsize", "risk", "current_pupilsize", "post_rest"]


def get_cycles(ids, task="Paintings"):
    b = pd.read_csv(SOURCE / f"{task}Behaviour.csv", header=int(task == "Paintings"))
    b = b.rename(columns={"true ID": "trueID", "TrueID": "trueID"})
    h = pd.read_csv(SOURCE / f"{task}Pupil.csv")
    b = b[b.trueID.isin(ids)].sort_values(["trueID", "round"]).copy()
    assert not b.duplicated(["trueID", "round"]).any()
    b["cycle"] = (b["round"] + 1) // 2
    groups = b.groupby(["trueID", "cycle"], sort=True)
    assert groups.half.nunique().eq(1).all() and groups.risk.nunique().eq(1).all()
    cycles = groups.agg(half=("half", "first"), decision_round=("round", "first"),
                        risk=("risk", "first"), performance=("performance", "first"),
                        cycle_score=("performance", "mean"), screens=("performance", "count")).reset_index()
    assert cycles.decision_round.eq(2 * cycles.cycle - 1).all()
    assert np.isfinite(cycles[["performance", "cycle_score", "risk"]]).all().all()
    h = h.loc[h.phase.eq(0) & h.trueID.isin(ids), ["trueID", "round", "pupilsize"]]
    h = h.rename(columns={"round": "cycle", "pupilsize": "current_pupilsize"})
    cycles = cycles.merge(h, on=["trueID", "cycle"], how="left", validate="one_to_one")
    return cycles.sort_values(["trueID", "half", "cycle"])


def continuous_cycles(ids, task="Paintings"):
    cycles = get_cycles(ids, task).sort_values(["trueID", "cycle"]).copy()
    assert cycles.half.isin([1, 2]).all()
    cycles["post_rest"] = cycles.half.eq(2).astype(int)
    by_person = cycles.groupby("trueID")
    # Weight all completed screens equally, even when exploration pupil is missing.
    completed = cycles.cycle_score * cycles.screens
    previous_sum = completed.groupby(cycles.trueID).cumsum() - completed
    previous_count = by_person.screens.cumsum() - cycles.screens
    cycles["historical_performance"] = previous_sum / previous_count.where(previous_count > 0)
    cycles["historical_pupilsize"] = by_person.current_pupilsize.transform(
        lambda values: values.expanding().mean().shift(1)
    )
    return cycles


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
            required = BASE + ["current_pupilsize"]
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
