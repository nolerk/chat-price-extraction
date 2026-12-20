from __future__ import annotations

import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

from ..utils import data, device
from ..candgen.regex import dialog_candidates
from ..utils.outputs import evaluate_and_save

DEFAULT_CFG = dict(
    tag="qa",
    model="ai-forever/ruBert-base",
    max_len=384,
    stride=128,
    epochs=3,
    lr=3e-5,
    bs=16,
    grad_accum=1,
    eval_bs=64,
    warmup=0.06,
    wd=0.01,
    seed=42,
    fp16=True,
    multi_gpu=True,
    misalign_penalty=10.0,
    debug=False,
)
CFG = dict(DEFAULT_CFG)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def question(d):
    return f"{d.vertical}: какую цену предложил покупатель?"


def answer_span(d, offsets):
    if not d.has_price:
        return None
    order = [i for i, m in enumerate(d.messages) if m.buyer] + [i for i, m in enumerate(d.messages) if not m.buyer]
    for i in order:
        j = d.messages[i].text.find(d.target)
        if j >= 0:
            s = offsets[i] + j
            return s, s + len(d.target)
    return None


def cand_spans(d, offsets):
    return [(offsets[c.msg_idx] + c.start, offsets[c.msg_idx] + c.end, c.text) for c in dialog_candidates(d)]


def encode(dialogs, tok, train: bool):
    qs, ctxs, meta = [], [], []
    for d in dialogs:
        text, offs = data.render(d)
        span = answer_span(d, offs) if train else None
        if train and d.has_price and span is None:
            continue
        qs.append(question(d)); ctxs.append(text); meta.append((d, text, offs, span))
    enc = tok(qs, ctxs, truncation="only_second", max_length=CFG["max_len"], stride=CFG["stride"],
              return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")
    feats = []
    for k in range(len(enc["input_ids"])):
        ex = enc["overflow_to_sample_mapping"][k]
        seq = enc.sequence_ids(k)
        offsets = [o if seq[i] == 1 else None for i, o in enumerate(enc["offset_mapping"][k])]
        f = dict(input_ids=enc["input_ids"][k], attention_mask=enc["attention_mask"][k], ex=ex, offsets=offsets)
        if "token_type_ids" in enc:
            f["token_type_ids"] = enc["token_type_ids"][k]
        if train:
            span = meta[ex][3]
            sp = ep = 0
            if span is not None:
                s, e = span
                toks = [i for i, o in enumerate(offsets) if o is not None]
                if toks and offsets[toks[0]][0] <= s and offsets[toks[-1]][1] >= e:
                    sp = next(i for i in toks if offsets[i][1] > s)
                    ep = next(i for i in reversed(toks) if offsets[i][0] < e)
            f["start_positions"], f["end_positions"] = sp, ep
        feats.append(f)
    return feats, meta


class DS(Dataset):
    KEYS = ("input_ids", "attention_mask", "token_type_ids", "start_positions", "end_positions")

    def __init__(self, feats): self.f = feats
    def __len__(self): return len(self.f)
    def __getitem__(self, i): return {k: torch.tensor(v) for k, v in self.f[i].items() if k in self.KEYS}


def _parallel(model):
    if CFG["multi_gpu"] and device.n_gpus() > 1:
        print(f"DataParallel on {device.n_gpus()} GPUs")
        return torch.nn.DataParallel(model)
    return model


def train_model(dialogs, tok):
    feats, _ = encode(dialogs, tok, train=True)
    pos = sum(f["start_positions"] > 0 for f in feats)
    print(f"train windows: {len(feats)} (with answer: {pos})")
    dev = device.get()
    model = _parallel(AutoModelForQuestionAnswering.from_pretrained(CFG["model"]).to(dev))
    dl = DataLoader(DS(feats), batch_size=CFG["bs"], shuffle=True,
                    num_workers=2 if sys.platform == "linux" else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    total = len(dl) * CFG["epochs"] // CFG["grad_accum"]
    sch = get_linear_schedule_with_warmup(opt, int(CFG["warmup"] * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=CFG["fp16"] and dev == "cuda")
    model.train()
    for ep in range(CFG["epochs"]):
        t0, run = time.time(), 0.0
        opt.zero_grad()
        for step, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = model(**b).loss.mean() / CFG["grad_accum"]
            scaler.scale(loss).backward()
            if (step + 1) % CFG["grad_accum"] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale() >= scale:
                    sch.step()
                opt.zero_grad()
            run += loss.item() * CFG["grad_accum"]
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{len(dl)} loss {run / (step + 1):.4f} {time.time() - t0:.0f}s", flush=True)
    return model


@torch.no_grad()
def score_candidates(model, dialogs, tok):
    feats, meta = encode(dialogs, tok, train=False)
    model.eval()
    dl = DataLoader(DS(feats), batch_size=CFG["eval_bs"])
    dev = device.get()
    S, E = [], []
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            o = model(**b)
        S.append(o.start_logits.float().cpu().numpy()); E.append(o.end_logits.float().cpu().numpy())
    S, E = np.concatenate(S), np.concatenate(E)
    best = {}
    cands = {}
    for k, f in enumerate(feats):
        ex = f["ex"]
        if ex not in cands:
            d, _, offs, _ = meta[ex]
            cands[ex] = cand_spans(d, offs)
        offsets = f["offsets"]
        toks = [i for i, o in enumerate(offsets) if o is not None]
        if not toks:
            continue
        lo, hi = offsets[toks[0]][0], offsets[toks[-1]][1]
        null = S[k, 0] + E[k, 0]
        for ci, (cs, ce, _) in enumerate(cands[ex]):
            if cs < lo or ce > hi:
                continue
            st = next(i for i in toks if offsets[i][1] > cs)
            en = next(i for i in reversed(toks) if offsets[i][0] < ce)
            sc = float(S[k, st] + E[k, en] - null)
            if offsets[st][0] < cs or offsets[en][1] > ce:
                sc -= CFG["misalign_penalty"]
            if sc > best.get((ex, ci), -1e9):
                best[(ex, ci)] = sc
    rows = []
    for (ex, ci), sc in best.items():
        d = meta[ex][0]
        cs, ce, ctext = cands[ex][ci]
        rows.append(dict(chat_id=d.chat_id, vertical=d.vertical, text=ctext, start=cs, end=ce, score=sc))
    return pd.DataFrame(rows, columns=["chat_id", "vertical", "text", "start", "end", "score"])


def _setup(cfg):
    CFG.clear(); CFG.update(DEFAULT_CFG, **{k: v for k, v in cfg.items() if k in DEFAULT_CFG})
    seed_all(CFG["seed"])
    print("device", device.get(), "| gpus", device.n_gpus(), "|", CFG)


def train(model_dir, **cfg) -> None:
    _setup(cfg)
    tok = AutoTokenizer.from_pretrained(CFG["model"])
    model = train_model(data.load_split("train", CFG["debug"]), tok)
    getattr(model, "module", model).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)


def predict(model_dir, out, **cfg) -> None:
    _setup(cfg)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = _parallel(AutoModelForQuestionAnswering.from_pretrained(model_dir).to(device.get()))
    va, te = data.load_split("val", CFG["debug"]), data.load_split("test", CFG["debug"])
    evaluate_and_save(score_candidates(model, va, tok), score_candidates(model, te, tok), va, te, out, CFG)
