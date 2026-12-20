from __future__ import annotations

import math
import re

import pandas as pd

from ..candgen.regex import Candidate, dialog_candidates, tokenize
from ..utils.data import Dialog

_MULT = [
    (re.compile(r"^(млн|миллион\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|мил|мл|миль|м|кк)$", re.I), 1e6),
    (re.compile(r"^(тыс\w*|тыщ\w*|т|тр|к|k|тис\w*|тыч|тыр|тч|тсч|тым|ток|косар\w*|кос)$", re.I), 1e3),
]
_WORD_VAL = {
    "один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "двадцать": 20,
    "тридцать": 30, "сорок": 40, "пятьдесят": 50, "писят": 50, "шестьдесят": 60,
    "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900, "полтора": 1.5, "полторы": 1.5,
    "сотку": 100, "сотка": 100, "сотню": 100, "десятку": 10, "пятерку": 5, "пятёрку": 5,
    "тысячу": 1e3, "тысяча": 1e3, "косарь": 1e3, "миллион": 1e6, "лям": 1e6, "лимон": 1e6,
}


def parse_value(text: str) -> float:
    t = text.lower().replace(" ", " ")
    nums = re.findall(r"\d+(?:[ .,’']\d+)*", t)
    if nums:
        raw = nums[0]
        groups = re.split(r"[ .,’']", raw)
        if len(groups) > 1 and all(len(g) == 3 for g in groups[1:]):
            v = float("".join(groups))
        elif len(groups) == 2:
            v = float(f"{groups[0]}.{groups[1]}")
        else:
            v = float(groups[0])
    else:
        v = None
        for w in re.findall(r"[^\W\d_]+", t):
            if w not in _WORD_VAL:
                continue
            w_val = _WORD_VAL[w]
            if v is None or w_val < 1000:
                v = (v or 0) + w_val
            else:
                v = v * w_val
        if v is None:
            return float("nan")
    tail = re.sub(r"^[\d .,’']+", "", t).strip(" .")
    for w in re.findall(r"[^\W\d_]+", tail)[:1]:
        for rx, mult in _MULT:
            if rx.match(w):
                return v * mult
    return v


def log_value(text: str) -> float:
    v = parse_value(text)
    return math.log10(v) if v > 0 else -1.0


KW = {
    "za": r"\bза\b",
    "otdat": r"отдад|отдаш|отдай|отдади|продад|продади|прода[её]т",
    "ustup": r"уступ|скин|скидк|подвин",
    "torg": r"торг",
    "gotov": r"готов|рассмотр|соглас|устроит|договор|сойд",
    "predl": r"предлаг|предложить|предложени",
    "budget": r"бюджет|в пределах|максимум|не более|потолок|лимит|есть на руках|наличны",
    "buy": r"возьм|заберу|куплю|купить|забрать|приобр|снять|сниму",
    "price": r"цен[аеуы]|стоимост|стоит|почем|почём|сколько",
    "do": r"\bдо\b|\bот\b|\bпо\b|\bоколо\b|\bпримерно\b|\bрайон",
    "year": r"\bгод|\bг\.|\bгг\b|выпуск",
    "time": r"\bчас|\bмин|утр|вечер|\bдн[яеи]|недел|\bсуток|\bсутки",
    "km": r"\bкм\b|пробег|тыс\.?\s*км",
    "area": r"м2|м²|кв\.?\s*м|\bкв\b|квадрат|сот(?:ок|ки)\b|га\b|этаж",
    "qty": r"\bшт|штук|\bкг\b|\bл\b|литр|размер|\bсм\b|\bмм\b|\bр-р",
    "age": r"\bлет\b|\bгода\b|возраст",
    "phone": r"\+7|8\s*9\d\d|<PHONE",
    "neg": r"\bнет\b|\bне\b|неинтерес|не могу|продан",
    "exch": r"обмен|меня[юе]",
    "month": r"в месяц|/мес|ежемесячн|аренд|сним",
}
KW_RE = {k: re.compile(v, re.I) for k, v in KW.items()}
INNER_CONN = re.compile(r"[-/+:]")


def _kw_flags(prefix: str, text: str) -> dict:
    return {f"{prefix}_{k}": int(bool(r.search(text))) for k, r in KW_RE.items()}


def _unit_cat(c: Candidate) -> str:
    tail = re.sub(r"^[\d\s.,’'-]+", "", c.text.lower()).strip(" .")
    if not tail:
        return "none"
    w = re.findall(r"[^\W\d_]+|[₽$€]", tail)
    w = w[-1] if w else tail
    if re.match(r"^(р|руб\w*|₽|рэ)$", w):
        return "rub"
    if re.match(r"^(\$|€|доллар\w*|бакс\w*|евро|usd)$", w):
        return "fx"
    for rx, mult in _MULT:
        if rx.match(w):
            return "k" if mult == 1e3 else "m"
    if re.match(r"^(шт|штук\w*|кв|куб|м)$", w):
        return "qty"
    if re.match(r"^(мес|месяц\w*|сут\w*|час)$", w):
        return "period"
    return "other"


def _neighbour_kinds(toks: list[tuple[int, int, str]], start: int, end: int) -> tuple[str, str]:
    prev_k = next((k for _, e, k in reversed(toks) if e <= start), "BOS")
    next_k = next((k for s, _, k in toks if s >= end), "EOS")
    return prev_k, next_k


def _char_class(ch: str, keep: str) -> str:
    if ch in keep:
        return ch
    if ch.isalpha():
        return "A"
    if ch.isdigit():
        return "D"
    return "O"


def dialog_features(d: Dialog) -> list[dict]:
    cands = dialog_candidates(d)
    if not cands:
        return []
    msgs = d.messages
    n_msgs = len(msgs)
    texts_lower = [m.text.lower() for m in msgs]
    seller_texts = [t for t, m in zip(texts_lower, msgs) if not m.buyer]
    buyer_cands = [c for c in cands if c.buyer]
    seller_vals = [log_value(c.text) for c in cands if not c.buyer]
    seller_max = max(seller_vals) if seller_vals else -1.0
    buyer_num_msgs = sorted({c.msg_idx for c in buyer_cands})
    start_order = {}
    for c in sorted(cands, key=lambda c: (c.msg_idx, c.start)):
        start_order.setdefault((c.msg_idx, c.start), len(start_order))
    max_end, min_start = {}, {}
    for c in cands:
        if INNER_CONN.search(c.text):
            continue
        k1, k2 = (c.msg_idx, c.start), (c.msg_idx, c.end)
        max_end[k1] = max(max_end.get(k1, -1), c.end)
        min_start[k2] = min(min_start.get(k2, 10**9), c.start)

    msg_ctx = {}
    rows = []
    for c in cands:
        i = c.msg_idx
        text = msgs[i].text
        if i not in msg_ctx:
            prev_seller = next((texts_lower[j] for j in range(i - 1, -1, -1) if not msgs[j].buyer), "")
            next_seller = next((texts_lower[j] for j in range(i + 1, n_msgs) if not msgs[j].buyer), "")
            msg_ctx[i] = (tokenize(text), prev_seller, next_seller)
        toks, prev_seller, next_seller = msg_ctx[i]
        prev_k, next_k = _neighbour_kinds(toks, c.start, c.end)
        prev_ch = text[c.start - 1] if c.start > 0 else ""
        next_ch = text[c.end] if c.end < len(text) else ""
        left = text[max(0, c.start - 40):c.start]
        right = text[c.end:c.end + 40]
        lv = log_value(c.text)
        span_end = max_end.get((i, c.start), -1)
        span_start = min_start.get((i, c.end), -1)
        r = {
            "chat_id": d.chat_id,
            "vertical": d.vertical,
            "text": c.text,
            "msg_idx": i,
            "start": c.start,
            "end": c.end,
            "label": int(d.target is not None and c.text == d.target),
            "buyer": int(c.buyer),
            "msg_rel": i / max(1, n_msgs - 1),
            "msg_from_end": n_msgs - 1 - i,
            "n_msgs": n_msgs,
            "buyer_num_msg_rank": buyer_num_msgs.index(i) if c.buyer else -1,
            "n_buyer_num_msgs": len(buyer_num_msgs),
            "start_order": start_order[(i, c.start)],
            "n_cands": len(cands),
            "n_buyer_cands": len(buyer_cands),
            "is_first_msg": int(i == 0),
            "n_tokens": c.n_tokens,
            "n_chars": len(c.text),
            "has_digit": int(c.has_digit),
            "has_unit": int(c.has_unit),
            "unit_cat": _unit_cat(c),
            "inner_conn": int(bool(INNER_CONN.search(c.text))),
            "ends_dot": int(c.text.endswith(".")),
            "has_space": int(" " in c.text or "\u00a0" in c.text),
            "n_digits": sum(ch.isdigit() for ch in c.text),
            "prev_kind": prev_k,
            "next_kind": next_k,
            "prev_ch": _char_class(prev_ch, ".,-/+: \n"),
            "next_ch": _char_class(next_ch, ".,-/+: ?!)\n"),
            "longest_right": int(span_end == c.end),
            "longest_left": int(span_start == c.start),
            "ext_right_chars": max(0, max_end.get((i, c.start), c.end) - c.end),
            "maximal": int(span_end == c.end and span_start == c.start),
            "log_value": lv,
            "seller_max_log": seller_max,
            "rel_seller": lv - seller_max if seller_max > 0 and lv > 0 else 0.0,
            "lower_than_seller": int(seller_max > 0 and 0 < lv < seller_max),
            "looks_year": int(bool(re.fullmatch(r"(19[5-9]\d|20[0-3]\d)", c.text))),
            "msg_len": len(text),
            "msg_q": int("?" in text),
            "right_q": int("?" in right[:15]),
            "seller_repeats": int(any(c.text in t for t in seller_texts)),
            "seller_said_before": int(c.text.lower() in prev_seller),
        }
        r.update(_kw_flags("l", left.lower()))
        r.update(_kw_flags("r", right.lower()))
        r.update(_kw_flags("m_x", text.lower()))
        ns_flags = _kw_flags("ns_x", next_seller[:200])
        r.update({k: v for k, v in ns_flags.items() if k in ("ns_x_neg", "ns_x_otdat", "ns_x_gotov")})
        rows.append(r)
    return rows


def candidate_table(dialogs: list[Dialog]) -> pd.DataFrame:
    return pd.DataFrame([row for d in dialogs for row in dialog_features(d)])


META_COLS = ["chat_id", "text", "msg_idx", "start", "end", "label", "score"]
CAT_COLS = ["vertical", "unit_cat", "prev_kind", "next_kind", "prev_ch", "next_ch"]


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]
