from __future__ import annotations

import argparse
import ast
import importlib
import json
from pathlib import Path

from .utils import device
from .utils.paths import MODELS, OUT

CFG_FILE = "pricex_cfg.json"

_LLM = dict(module="models.llm", model="Qwen/Qwen2.5-3B-Instruct", max_dialog_chars=2000, bs=8, train_bs=4,
            grad_accum=4, lr=1e-4, epochs=1)
PRESETS = {
    "ranker": dict(module="models.ranker", tag="ranker"),
    "qa": dict(module="models.qa", tag="qa", model="ai-forever/ruBert-base"),
    "qa_xlmr": dict(module="models.qa", tag="qa_xlmr", model="xlm-roberta-large", lr=1.5e-5, warmup=0.1),
    "llmlora": dict(_LLM, tag="llmlora", neg_ratio=1.0),
    "llmlora_all": dict(_LLM, tag="llmlora_all", neg_ratio=None),
    "gliner": dict(module="candgen.gliner", tag="gliner"),
    "gliner_zs": dict(module="candgen.gliner", tag="gliner_zs", zero_shot=True),
}


def parse_overrides(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        try:
            out[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            out[key] = {"true": True, "false": False, "none": None}.get(raw.lower(), raw)
    return out


def _module(cfg: dict):
    return importlib.import_module(f".{cfg['module']}", __package__)


def train(name: str, models_dir: Path = MODELS, **overrides) -> Path:
    cfg = {**PRESETS[name], **overrides}
    if cfg.get("zero_shot"):
        raise SystemExit(f"{name} не обучается: это модель без дообучения, запускайте predict")
    model_dir = Path(models_dir) / name
    model_dir.mkdir(parents=True, exist_ok=True)
    _module(cfg).train(model_dir, **cfg)
    (model_dir / CFG_FILE).write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    print(f"модель сохранена в {model_dir}")
    return model_dir


def predict(name: str, models_dir: Path = MODELS, out: Path = OUT, **overrides) -> None:
    model_dir = Path(models_dir) / name
    saved = model_dir / CFG_FILE
    if saved.exists():
        cfg = {**json.loads(saved.read_text()), **overrides}
    elif PRESETS[name].get("zero_shot"):
        cfg = {**PRESETS[name], **overrides}
    else:
        raise SystemExit(f"нет обученной модели в {model_dir}: сначала scripts/train.py {name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    _module(cfg).predict(model_dir, Path(out), **cfg)


def add_device_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", default="auto", help=f"{device.CHOICES} (default: auto)")


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("models", nargs="+", choices=list(PRESETS), metavar="MODEL",
                   help="one or more of: " + ", ".join(PRESETS))
    add_device_arg(p)
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE",
                   help="override preset parameters, e.g. bs=8 debug=true")
    p.add_argument("--models-dir", type=Path, default=MODELS)


def configure_device(spec: str) -> None:
    try:
        device.configure(spec)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"--device: {e}")
