from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import GroupKFold

from ..utils import data, device, metric, select, submit
from ..utils.paths import CACHE, ROOT
from .features import CAT_COLS, candidate_table, feature_cols

SEED = 42
N_FOLDS = 5
PARAMS = dict(
    iterations=1500,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3,
    loss_function="Logloss",
    eval_metric="Logloss",
    random_seed=SEED,
    od_type="Iter",
    od_wait=100,
    verbose=0,
    thread_count=-1,
    train_dir=str(CACHE / "catboost_info"),
)


def _code_hash() -> str:
    h = hashlib.md5()
    here = Path(__file__).resolve().parent
    for f in (here.parent / "candgen" / "regex.py", here / "features.py"):
        h.update(f.read_bytes())
    return h.hexdigest()[:8]


def table(split: str, dialogs: list[data.Dialog]) -> pd.DataFrame:
    path = CACHE / f"cands_{split}_{_code_hash()}.pkl"
    if path.exists():
        df = pd.read_pickle(path)
    else:
        df = candidate_table(data.load(split))
        CACHE.mkdir(exist_ok=True)
        df.to_pickle(path)
    return df[df.chat_id.isin({d.chat_id for d in dialogs})].reset_index(drop=True)


def _gpu_params() -> dict:
    if device.requested() != "cuda":
        return {}
    from catboost.utils import get_gpu_device_count

    device.check_count(get_gpu_device_count(), "CatBoost")
    return {"task_type": "GPU"}


def _pool(df: pd.DataFrame, cols: list[str], with_label: bool = True) -> Pool:
    return Pool(df[cols], label=df["label"] if with_label else None,
                cat_features=[c for c in CAT_COLS if c in cols])


def fit_folds(train: pd.DataFrame, iterations: int | None = None):
    cols = feature_cols(train)
    params = dict(PARAMS, **_gpu_params(), **({"iterations": iterations} if iterations else {}))
    oof = np.zeros(len(train))
    models = []
    for k, (tr_i, va_i) in enumerate(GroupKFold(n_splits=N_FOLDS).split(train, groups=train["chat_id"])):
        m = CatBoostClassifier(**params)
        m.fit(_pool(train.iloc[tr_i], cols), eval_set=_pool(train.iloc[va_i], cols), use_best_model=True)
        oof[va_i] = m.predict_proba(_pool(train.iloc[va_i], cols, False))[:, 1]
        print(f"  fold {k}: best_iter={m.get_best_iteration()}  logloss={m.get_best_score()['validation']['Logloss']:.4f}")
        models.append(m)
    return models, oof


def predict_proba(models, df: pd.DataFrame) -> np.ndarray:
    cols = feature_cols(df)
    return np.mean([m.predict_proba(_pool(df, cols, False))[:, 1] for m in models], axis=0)


KEEP = ["chat_id", "vertical", "text", "msg_idx", "start", "end", "score"]


def train(model_dir, iterations: int | None = None, debug: bool = False, **_) -> None:
    model_dir = Path(model_dir)
    dialogs = data.load_split("train", debug)
    train_df = table("train", dialogs)
    print(f"train: {len(train_df)} cands / {train_df.chat_id.nunique()} dialogs")
    models, oof = fit_folds(train_df, iterations)
    for k, m in enumerate(models):
        m.save_model(str(model_dir / f"fold{k}.cbm"))
    oof_top = select.top_candidates(train_df.assign(score=oof))
    thr = select.tune_thresholds(oof_top, dialogs)
    select.save_thresholds(thr, model_dir / "thresholds.json")
    print("thresholds (OOF):", {k: round(v, 3) for k, v in thr.items()})
    metric.report(select.apply(oof_top, thr, dialogs), dialogs, "ranker / OOF train")
    imp = pd.Series(models[0].get_feature_importance(), index=feature_cols(train_df)).sort_values(ascending=False)
    print("top features:", ", ".join(f"{k}={v:.1f}" for k, v in imp.head(15).items()))


def _score_split(models, split: str, debug: bool, out: Path):
    dialogs = data.load_split(split, debug)
    df = table(split, dialogs)
    df = df.assign(score=predict_proba(models, df))
    df[KEEP].to_pickle(out / f"cands_ranker_{split}.pkl")
    return df, dialogs


def predict(model_dir, out, debug: bool = False, **_) -> None:
    model_dir, out = Path(model_dir), Path(out)
    models = [CatBoostClassifier().load_model(str(p)) for p in sorted(model_dir.glob("fold*.cbm"))]
    thr = select.load_thresholds(model_dir / "thresholds.json")
    va_df, va = _score_split(models, "val", debug, out)
    preds = select.predict(va_df, thr, va)
    metric.report(preds, va, "ranker / val (пороги по OOF train)")
    print("errors:", dict(metric.error_kinds(preds, va)))
    submit.write(preds, va, out / "val_ranker.csv")
    _score_split(models, "test", debug, out)
