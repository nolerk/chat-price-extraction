from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import metric, select, submit


def evaluate_and_save(cv: pd.DataFrame, ct: pd.DataFrame, va, te, out: str, cfg: dict) -> None:
    tag = cfg["tag"]
    cv.to_pickle(f"{out}/cands_{tag}_val.pkl")
    ct.to_pickle(f"{out}/cands_{tag}_test.pkl")
    top = select.top_candidates(cv)
    m_h = metric.report(select.cross_apply(top, va), va, f"{tag} / val (2-fold thr)")
    thr = select.tune_thresholds(top, va)
    pv = select.apply(top, thr, va)
    m_o = metric.report(pv, va, f"{tag} / val (thr on val)")
    submit.write(pv, va, f"{out}/val_{tag}.csv")
    Path(f"{out}/thr_{tag}.json").write_text(json.dumps(thr, indent=2))
    submit.write(select.predict(ct, thr, te), te, f"{out}/answer_{tag}.csv")
    log = "\n".join([f"{tag}: val honest macro-F1 {m_h:.4f}", f"val optimistic macro-F1 {m_o:.4f}; thr {thr}",
                     json.dumps(cfg, ensure_ascii=False)])
    Path(f"{out}/metrics_{tag}.txt").write_text(log)
    print(log)
