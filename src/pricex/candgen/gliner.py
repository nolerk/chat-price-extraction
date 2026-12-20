from __future__ import annotations

import random
import re
import tempfile
import time

import pandas as pd

from ..utils import data, device

MODEL = "urchade/gliner_multi-v2.1"
LABEL = "цена"

DEFAULT_CFG = dict(
    tag="gliner",
    model=MODEL,
    threshold=0.05,
    lr=2e-5,
    others_lr=1e-4,
    epochs=1,
    bs=8,
    neg_ratio=1.0,
    max_steps=None,
    zero_shot=False,
    seed=42,
    debug=False,
)

_WORD = re.compile(r"\d+|[^\W\d_]+|\S")
_EDGE = "\"'«»“”„`*•.,:;!?()[]{} \t\u00a0"
_GLUED_PREFIX = re.compile(r"^[^\W\d_]+(?=\d)")
_GLUED_SUFFIX = re.compile(r"(?<=\d)[^\W\d_]{3,}$")
_RANGE = re.compile(r"\s*[-–—]\s*")


class FineSplitter:
    def __call__(self, text):
        for m in _WORD.finditer(text):
            yield m.group(0), m.start(), m.end()


def variants(span: str) -> list[str]:
    out = []
    for s in (span, span.strip(_EDGE), span.strip(_EDGE.replace(".", ""))):
        for p in [s] + _RANGE.split(s):
            for v in (p, _GLUED_PREFIX.sub("", p), _GLUED_SUFFIX.sub("", p)):
                v = v.strip(" \t\u00a0")
                if v and any(ch.isdigit() or ch.isalpha() for ch in v) and v not in out:
                    out.append(v)
    return out


def load(model: str = MODEL):
    from gliner import GLiNER
    m = GLiNER.from_pretrained(model)
    m.data_processor.words_splitter = FineSplitter()
    return m.to(device.get())


def _messages(dialogs, buyer_only=True):
    return [(d, i, msg.text) for d in dialogs for i, msg in enumerate(d.messages)
            if msg.text.strip() and (msg.buyer or not buyer_only)]


def predict_spans(m, dialogs, threshold: float = 0.05, buyer_only: bool = True, batch_size: int = 32) -> pd.DataFrame:
    m.eval()
    items = _messages(dialogs, buyer_only)
    rows, t0 = [], time.time()
    for k in range(0, len(items), batch_size):
        chunk = items[k:k + batch_size]
        ents = m.inference([t for _, _, t in chunk], [LABEL], threshold=threshold, flat_ner=False,
                           batch_size=batch_size)
        for (d, i, text), es in zip(chunk, ents):
            for e in es:
                span = text[e["start"]:e["end"]]
                for v in variants(span):
                    if v in text:
                        rows.append(dict(chat_id=d.chat_id, vertical=d.vertical, text=v,
                                         score=float(e["score"]), msg_idx=i, raw=span))
        if (k // batch_size) % 100 == 0:
            print(f"gliner {k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows, columns=["chat_id", "vertical", "text", "score", "msg_idx", "raw"])
    return df.sort_values("score", ascending=False).drop_duplicates(["chat_id", "text"]).reset_index(drop=True)


def example(text: str, target: str | None) -> dict:
    words = list(FineSplitter()(text))
    ner = []
    if target:
        for m in re.finditer(re.escape(target), text):
            s = next((j for j, (_, a, _) in enumerate(words) if a == m.start()), None)
            e = next((j for j, (_, _, b) in enumerate(words) if b == m.end()), None)
            if s is not None and e is not None and e >= s:
                ner.append([s, e, LABEL])
    return {"tokenized_text": [w for w, _, _ in words], "ner": ner}


def train_examples(dialogs, neg_ratio=1.0, seed=42) -> list[dict]:
    pos, neg = [], []
    for d, _, text in _messages(dialogs):
        ex = example(text, d.target if d.has_price else None)
        if ex["ner"]:
            pos.append(ex)
        elif any(ch.isdigit() for ch in text) or not d.has_price:
            neg.append(ex)
    rng = random.Random(seed)
    rng.shuffle(neg)
    ex = pos + (neg if neg_ratio is None else neg[:int(len(pos) * neg_ratio)])
    rng.shuffle(ex)
    print(f"gliner train: {len(ex)} сообщений (с ценой {len(pos)})")
    return ex


def _fit(m, dialogs, out_dir: str, cfg: dict):
    from gliner.training import Trainer, TrainingArguments

    ex = train_examples(dialogs, cfg["neg_ratio"], cfg["seed"])
    per_step = cfg["bs"] * max(1, device.n_gpus())
    steps = cfg["max_steps"] or cfg["epochs"] * (len(ex) + per_step - 1) // per_step
    args = TrainingArguments(
        output_dir=out_dir, learning_rate=cfg["lr"], others_lr=cfg["others_lr"], weight_decay=0.01,
        others_weight_decay=0.01, lr_scheduler_type="linear", warmup_steps=int(0.1 * steps),
        per_device_train_batch_size=cfg["bs"], max_steps=steps, save_strategy="no", logging_steps=50,
        bf16=False, fp16=device.is_cuda(), use_cpu=not device.is_cuda(), dataloader_num_workers=0,
        seed=cfg["seed"], report_to="none")
    m.train()
    trainer = Trainer(model=m, args=args, train_dataset=ex, data_collator=m._create_data_collator(),
                      processing_class=m.data_processor.transformer_tokenizer)
    trainer.use_apex = False
    loss = trainer.train().training_loss
    assert loss > 0, "gliner пропустил все шаги обучения (ошибки внутри training_step)"
    m.data_processor.words_splitter = FineSplitter()
    return m


def coverage(cands: pd.DataFrame, dialogs) -> dict:
    pos = [d for d in dialogs if d.has_price]
    by = cands.groupby("chat_id")["text"].agg(set).to_dict()
    hit = sum(d.target in by.get(d.chat_id, ()) for d in pos)
    n = cands.groupby("chat_id").size().reindex([d.chat_id for d in dialogs], fill_value=0)
    return dict(coverage=round(hit / len(pos), 4), hit=hit, pos=len(pos),
                median=float(n.median()), p90=float(n.quantile(0.9)))


def report(cands: pd.DataFrame, dialogs) -> None:
    from .regex import dialog_candidates
    regex = pd.DataFrame([dict(chat_id=d.chat_id, text=c.text) for d in dialogs for c in dialog_candidates(d)]).drop_duplicates()
    print("regex (текущие)     ", coverage(regex, dialogs))
    for thr in (0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"gliner score>={thr:<5}", coverage(cands[cands.score >= thr], dialogs))
    print("regex ∪ gliner      ", coverage(pd.concat([regex, cands[["chat_id", "text"]]]).drop_duplicates(), dialogs))


def _setup(cfg) -> dict:
    import torch

    cfg = {**DEFAULT_CFG, **{k: v for k, v in cfg.items() if k in DEFAULT_CFG}}
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    print("device", device.get(), "|", cfg)
    return cfg


def train(model_dir, **cfg) -> None:
    cfg = _setup(cfg)
    m = load(cfg["model"])
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        m = _fit(m, data.load_split("train", cfg["debug"]), tmp, cfg)
    print(f"train {time.time() - t0:.0f}s")
    m.save_pretrained(model_dir)


def predict(model_dir, out, **cfg) -> None:
    from ..utils.outputs import evaluate_and_save

    cfg = _setup(cfg)
    m = load(cfg["model"] if cfg["zero_shot"] else str(model_dir))
    va, te = data.load_split("val", cfg["debug"]), data.load_split("test", cfg["debug"])
    t0 = time.time()
    cv = predict_spans(m, va, cfg["threshold"])
    ct = predict_spans(m, te, cfg["threshold"])
    print(f"inference val+test {time.time() - t0:.0f}s")
    report(cv, va)
    cols = ["chat_id", "vertical", "text", "score"]
    evaluate_and_save(cv[cols], ct[cols], va, te, out, cfg)
