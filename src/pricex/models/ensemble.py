from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..utils import data, metric, select, submit
from ..utils.data import VERTICALS
from ..utils.paths import OUT, ROOT



def _source(src: str, split: str) -> pd.DataFrame | None:
    p = OUT / f"cands_{src}_{split}.pkl"
    if not p.exists():
        print(f"  [skip] нет {p.name}")
        return None
    df = pd.read_pickle(p)
    return df.groupby(["chat_id", "vertical", "text"], as_index=False)["score"].max()


def build(sources: list[str], split: str, dialogs) -> tuple[pd.DataFrame, list[str]]:
    merged, used = None, []
    for src in sources:
        df = _source(src, split)
        if df is None:
            continue
        used.append(src)
        df = df.rename(columns={"score": f"{src}_score"})
        g = df.groupby("chat_id")[f"{src}_score"]
        df[f"{src}_rank"] = g.rank(ascending=False, method="min")
        df[f"{src}_top"] = (df[f"{src}_rank"] == 1).astype(int)
        df[f"{src}_gap"] = df[f"{src}_score"] - g.transform("max")
        merged = df if merged is None else merged.merge(df, on=["chat_id", "vertical", "text"], how="outer")
    gold = {d.chat_id: d.target for d in dialogs}
    merged["label"] = [int(gold.get(c) == t) for c, t in zip(merged.chat_id, merged.text)]
    feats = []
    for src in used:
        s = f"{src}_score"
        merged[f"{src}_has"] = merged[s].notna().astype(int)
        merged[s] = merged[s].fillna(merged[s].min() - 1)
        merged[f"{src}_rank"] = merged[f"{src}_rank"].fillna(50)
        merged[f"{src}_top"] = merged[f"{src}_top"].fillna(0)
        merged[f"{src}_gap"] = merged[f"{src}_gap"].fillna(merged[f"{src}_gap"].min() - 1)
        feats += [s, f"{src}_rank", f"{src}_top", f"{src}_gap", f"{src}_has"]
    merged["n_agree"] = merged[[f"{s}_top" for s in used]].sum(axis=1)
    feats.append("n_agree")
    for src in used:
        g = merged.groupby("chat_id")[f"{src}_score"]
        merged[f"{src}_dmax"] = g.transform("max")
        second = g.transform(lambda x: np.sort(x.values)[-2] if len(x) > 1 else x.min() - 1)
        merged[f"{src}_margin"] = merged[f"{src}_dmax"] - second
        feats += [f"{src}_dmax", f"{src}_margin"]
    for v in VERTICALS:
        merged[f"v_{v}"] = (merged.vertical == v).astype(int)
        feats.append(f"v_{v}")
    return merged, feats


SUBMISSION_SOURCES = ["ranker", "qa", "qa_xlmr", "llmlora", "llmlora_all"]


def discover() -> list[str]:
    tags = sorted(p.name[len("cands_"):-len("_val.pkl")] for p in OUT.glob("cands_*_val.pkl"))
    tags = [t for t in tags if (OUT / f"cands_{t}_test.pkl").exists() and not t.startswith("ranker_oof")]
    order = SUBMISSION_SOURCES
    tags.sort(key=lambda t: (order.index(t) if t in order else len(order), t))
    print("sources:", tags)
    return tags


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _report_honest(top: pd.DataFrame, va, name: str) -> float:
    m = metric.report(select.cross_apply(top, va), va, f"{name} / val (honest)")
    cs = select.cross_scores(top, va)
    print(f"{name} / val honest, 20 разбиений: {cs.mean():.4f} ± {cs.std():.4f}")
    return m


def run(sources: list[str], out: str | Path) -> float:
    va, te = data.load("val"), data.load("test")
    V, feats = build(sources, "val", va)
    T, feats_t = build(sources, "test", te)
    assert feats == feats_t, f"разные источники для val и test: {feats} vs {feats_t}"
    print("features:", feats)
    oof = np.zeros(len(V))
    for tr_i, te_i in GroupKFold(n_splits=5).split(V, groups=V.chat_id):
        m = _model().fit(V.iloc[tr_i][feats], V.iloc[tr_i].label)
        oof[te_i] = m.predict_proba(V.iloc[te_i][feats])[:, 1]
    V["score"] = oof
    top = select.top_candidates(V)
    m_h = _report_honest(top, va, "ensemble")
    thr = select.tune_thresholds(top, va)
    print("thresholds:", {k: round(v, 3) for k, v in thr.items()})
    for src in [s for s in sources if f"{s}_score" in feats]:
        _report_honest(select.top_candidates(V.assign(score=V[f"{src}_score"])), va, f"{src} alone")
    model = _model().fit(V[feats], V.label)
    T["score"] = model.predict_proba(T[feats])[:, 1]
    preds = select.predict(T, thr, te)
    submit.write(preds, te, out)
    print(f"written {out}")
    return m_h
