from __future__ import annotations

import random
import string
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from ..utils import data, device
from ..candgen.regex import dialog_candidates
from ..utils.outputs import evaluate_and_save

LABELS = list(string.ascii_uppercase)

DEFAULT_CFG = dict(
    tag="llmlora",
    model="Qwen/Qwen2.5-3B-Instruct",
    max_dialog_chars=3000,
    max_options=24,
    bs=4,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    lr=1e-4,
    epochs=1,
    train_bs=4,
    grad_accum=4,
    neg_ratio=1.0,
    max_train=None,
    grad_ckpt=True,
    seed=42,
    debug=False,
)
CFG = dict(DEFAULT_CFG)

SYSTEM = (
    "Ты размечаешь переписки покупателя [B] и продавца [S] с сайта объявлений. "
    "Нужно найти цену, которую ПОКУПАТЕЛЬ сам предложил продавцу (своё предложение в торге, "
    "бюджет, «за сколько готов взять»). Цена продавца, цена из объявления, количество, год, "
    "пробег, площадь, время и прочие числа — не ответ. Если покупатель цену не предлагал — ответ 0. "
    "Если вариантов с одним числом несколько, выбери тот, который точно совпадает с тем, как "
    "цена записана у покупателя (с единицами вроде «к», «тыс», «₽», если они стоят рядом). "
    "Ответь одним символом: буквой варианта или 0."
)


def render(d):
    text, _ = data.render(d)
    m = CFG["max_dialog_chars"]
    return text if len(text) <= m else text[:m] + "\n…"


def options(d):
    seen, buyer, seller = set(), [], []
    for c in dialog_candidates(d):
        if c.text in seen:
            continue
        seen.add(c.text)
        (buyer if c.buyer else seller).append(c.text)
    return (buyer + seller)[:CFG["max_options"]]


def user_msg(d, opts):
    lines = [f"Категория: {d.vertical}", "Диалог:", render(d), "", "Варианты:",
             "0) покупатель цену не предлагал"]
    lines += [f"{LABELS[i]}) {o}" for i, o in enumerate(opts)]
    return "\n".join(lines)


def answer_idx(d, opts):
    if not d.has_price:
        return 0
    return 1 + opts.index(d.target) if d.target in opts else None


def prompt(tok, d, opts):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(d, opts)}],
        tokenize=False, add_generation_prompt=True)


def label_ids(tok):
    ids = [tok.encode(x, add_special_tokens=False) for x in ["0"] + LABELS]
    assert all(len(i) == 1 for i in ids), "метки должны быть одним токеном"
    return [i[0] for i in ids]


def last_logits(model, enc):
    try:
        out = model(**enc, logits_to_keep=1)
    except TypeError:
        out = model(**enc)
    return out.logits[:, -1, :]


def load_model():
    tok = AutoTokenizer.from_pretrained(CFG["model"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = device.is_cuda()
    model = AutoModelForCausalLM.from_pretrained(
        CFG["model"], torch_dtype=torch.float16 if cuda else torch.float32,
        device_map="auto" if cuda else None)
    return tok, model


@torch.no_grad()
def score(model, tok, dialogs):
    lids = label_ids(tok)
    model.eval()
    rows, t0 = [], time.time()
    items = [(d, options(d)) for d in dialogs]
    items = [(d, o) for d, o in items if o]
    dev = next(model.parameters()).device
    for i in range(0, len(items), CFG["bs"]):
        batch = items[i:i + CFG["bs"]]
        enc = tok([prompt(tok, d, o) for d, o in batch], return_tensors="pt", padding=True).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = last_logits(model, enc).float()
        logp = torch.log_softmax(logits[:, lids], dim=-1).cpu().numpy()
        for (d, o), lp in zip(batch, logp):
            for j, text in enumerate(o):
                rows.append(dict(chat_id=d.chat_id, vertical=d.vertical, text=text,
                                 score=float(lp[1 + j] - lp[0])))
        if (i // CFG["bs"]) % 100 == 0:
            print(f"score {i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows, columns=["chat_id", "vertical", "text", "score"])


def train_examples(train):
    rng = random.Random(CFG["seed"])
    pos, neg = [], []
    for d in train:
        o = options(d)
        if not o:
            continue
        k = answer_idx(d, o)
        if k is None:
            continue
        (pos if k > 0 else neg).append((d, o, k))
    rng.shuffle(neg)
    ex = pos + (neg if CFG["neg_ratio"] is None else neg[:int(len(pos) * CFG["neg_ratio"])])
    rng.shuffle(ex)
    if CFG["max_train"]:
        ex = ex[:CFG["max_train"]]
    print(f"train examples: {len(ex)} (pos {len(pos)}, neg used {len(ex) - min(len(pos), len(ex))})")
    return ex


def _disable_torchao_check():
    import importlib

    for name in ("peft.import_utils", "peft.tuners.lora.torchao"):
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "is_torchao_available"):
            mod.is_torchao_available = lambda *a, **k: False


def train_lora(model, tok, train):
    _disable_torchao_check()
    from peft import LoraConfig, get_peft_model

    if CFG["grad_ckpt"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    model.print_trainable_parameters()
    lids = torch.tensor(label_ids(tok))
    ex = train_examples(train)
    steps = (len(ex) + CFG["train_bs"] - 1) // CFG["train_bs"] * CFG["epochs"]
    opt = torch.optim.AdamW(trainable, lr=CFG["lr"], weight_decay=0.0)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps / CFG["grad_accum"]), steps // CFG["grad_accum"])
    dev = next(model.parameters()).device
    cuda = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    model.train()
    t0, run, n = time.time(), 0.0, 0
    for ep in range(CFG["epochs"]):
        for step, i in enumerate(range(0, len(ex), CFG["train_bs"])):
            batch = ex[i:i + CFG["train_bs"]]
            enc = tok([prompt(tok, d, o) for d, o, _ in batch], return_tensors="pt", padding=True).to(dev)
            y = torch.tensor([k for _, _, k in batch], device=dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
                logits = last_logits(model, enc)[:, lids.to(dev)].float()
                loss = torch.nn.functional.cross_entropy(logits, y) / CFG["grad_accum"]
            scaler.scale(loss).backward()
            if (step + 1) % CFG["grad_accum"] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scale = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale() >= scale:
                    sch.step()
                opt.zero_grad()
            run += loss.item() * CFG["grad_accum"]; n += 1
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{steps // CFG['epochs']} loss {run / n:.4f} {time.time() - t0:.0f}s", flush=True)
    if CFG["grad_ckpt"]:
        model.gradient_checkpointing_disable()
    return model


def _setup(cfg):
    CFG.clear(); CFG.update(DEFAULT_CFG, **{k: v for k, v in cfg.items() if k in DEFAULT_CFG})
    random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    print("device", device.get(), "| gpus", device.n_gpus(), "|", CFG)


def train(model_dir, **cfg) -> None:
    _setup(cfg)
    tok, model = load_model()
    model = train_lora(model, tok, data.load_split("train", CFG["debug"]))
    model.save_pretrained(model_dir)


def predict(model_dir, out, **cfg) -> None:
    _setup(cfg)
    _disable_torchao_check()
    from peft import PeftModel

    tok, model = load_model()
    model = PeftModel.from_pretrained(model, model_dir)
    va, te = data.load_split("val", CFG["debug"]), data.load_split("test", CFG["debug"])
    evaluate_and_save(score(model, tok, va), score(model, tok, te), va, te, out, CFG)
