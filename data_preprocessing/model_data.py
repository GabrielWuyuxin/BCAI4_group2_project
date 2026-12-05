"""Shared data paths and preprocessing for the packaged models."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
REPOSITORY = HERE.parents[1]
local_source = REPOSITORY / "data_preprocessing/processed_data/source_tables"
SOURCE = Path(os.environ.get("BCAI_DATA_DIR", local_source)).expanduser()
SPLITS = REPOSITORY / "data_preprocessing/processed_data/participant_train_validation_split.json"
KEY = ["trueID", "half", "cycle", "decision_round"]
FEATURES = ["historical_performance", "historical_heartrate", "risk", "current_heartrate"]
TARGET = "performance"


def get_cycles(ids, task="Paintings"):
    b = pd.read_csv(SOURCE / f"{task}Behaviour.csv", header=int(task == "Paintings"))
    b = b.rename(columns={"true ID": "trueID", "TrueID": "trueID"})
    h = pd.read_csv(SOURCE / f"{task}Heart.csv")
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
    h = h.loc[h.phase.eq(0) & h.trueID.isin(ids), ["trueID", "round", "heartrate"]]
    h = h.rename(columns={"round": "cycle", "heartrate": "current_heartrate"})
    cycles = cycles.merge(h, on=["trueID", "cycle"], how="left", validate="one_to_one")
    return cycles.sort_values(["trueID", "half", "cycle"])


def continuous_cycles(ids, task="Paintings"):
    cycles = get_cycles(ids, task).sort_values(["trueID", "cycle"]).copy()
    assert cycles.half.isin([1, 2]).all()
    cycles["post_rest"] = cycles.half.eq(2).astype(int)
    by_person = cycles.groupby("trueID")
    # Weight all completed screens equally, even when exploration heart is missing.
    completed = cycles.cycle_score * cycles.screens
    previous_sum = completed.groupby(cycles.trueID).cumsum() - completed
    previous_count = by_person.screens.cumsum() - cycles.screens
    cycles["historical_performance"] = previous_sum / previous_count.where(previous_count > 0)
    cycles["historical_heartrate"] = by_person.current_heartrate.transform(
        lambda values: values.expanding().mean().shift(1)
    )
    return cycles


def metrics(y, prediction):
    error = np.asarray(y) - prediction
    return dict(RMSE=float(np.sqrt(np.mean(error**2))), MAE=float(np.mean(np.abs(error))),
                R2=float(1 - sum(error**2) / sum((y - np.mean(y))**2)))


def save(name, frame):
    frame.to_csv(name, index=False, encoding="utf-8-sig", float_format="%.15g")
