from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .data import NONE, VERTICALS, Dialog
from .metric import macro_f1, score


def top_candidates(cands: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    idx = cands.groupby("chat_id")[score_col].idxmax()
    return cands.loc[idx, ["chat_id", "vertical", "text", score_col]].rename(columns={score_col: "score"})


def best_threshold(top: pd.DataFrame, gold: dict[str, str]) -> tuple[float, float]:
    if top.empty:
        return float("inf"), 0.0
    T = sum(t != NONE for t in gold.values())
    t = top.assign(correct=[int(gold.get(c) == x) for c, x in zip(top.chat_id, top.text)])
    t = t.sort_values("score", ascending=False)
    scores = t.score.to_numpy()
    C = np.cumsum(t.correct.to_numpy())
    P = np.arange(1, len(t) + 1)
    f1 = 2 * C / (P + T)
    i = int(np.argmax(f1))
    thr = (scores[i] + scores[i + 1]) / 2 if i + 1 < len(scores) else scores[i] - 1e-9
    return float(thr), float(f1[i])


def tune_thresholds(top: pd.DataFrame, dialogs: list[Dialog]) -> dict[str, float]:
    thr = {}
    for v in VERTICALS:
        gold = {d.chat_id: d.target for d in dialogs if d.vertical == v}
        thr[v], _ = best_threshold(top[top.vertical == v], gold)
    return thr


def apply(top: pd.DataFrame, thresholds: dict[str, float] | float, dialogs: list[Dialog]) -> dict[str, str]:
    preds = {d.chat_id: NONE for d in dialogs}
    for r in top.itertuples(index=False):
        thr = thresholds if isinstance(thresholds, (int, float)) else thresholds.get(r.vertical, 0.5)
        if r.score >= thr:
            preds[r.chat_id] = r.text
    return preds


def predict(cands: pd.DataFrame, thresholds: dict[str, float], dialogs: list[Dialog]) -> dict[str, str]:
    return apply(top_candidates(cands), thresholds, dialogs)


def save_thresholds(thr: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(thr, indent=2, ensure_ascii=False))


def load_thresholds(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def cross_apply(top: pd.DataFrame, dialogs: list[Dialog], seed: int = 0) -> dict[str, str]:
    ids = sorted({d.chat_id for d in dialogs})
    random.Random(seed).shuffle(ids)
    halves = [set(ids[::2]), set(ids[1::2])]
    preds = {}
    for a, b in ((0, 1), (1, 0)):
        da = [d for d in dialogs if d.chat_id in halves[a]]
        db = [d for d in dialogs if d.chat_id in halves[b]]
        thr = tune_thresholds(top[top.chat_id.isin(halves[a])], da)
        preds.update(apply(top[top.chat_id.isin(halves[b])], thr, db))
    return preds


def cross_scores(top: pd.DataFrame, dialogs: list[Dialog], n_seeds: int = 20) -> np.ndarray:
    return np.array([macro_f1(score(cross_apply(top, dialogs, seed=s), dialogs)) for s in range(n_seeds)])
