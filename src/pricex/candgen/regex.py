from __future__ import annotations

import re
from dataclasses import dataclass

from ..utils.data import Dialog

MAX_TOKENS = 10

TOKEN_RE = re.compile(r"\d+|[^\W\d_]+|[₽$€]|\S")
CONN = set(".,-/+:")

_WORD_NUMS = r"""
ноль|нол[ья]|
од(?:ин|на|ну|ной|но)|дв[ае]|дву[хм]|тр[еи]|трех|трёх|четыр[еи]\w*|
пят[ьи]|шест[ьи]|сем[ьи]|восем[ьи]|восьми|девят[ьи]|десят[ьи]|
\w+надцат[ьи]|двадцат[ьи]|тридцат[ьи]|сорок[а]?|
пятьдесят|пятьсят|шестьдесят|семьдесят|восемьдесят|девяност[оа]|
писят|пиисят|полтос|полтинник\w*|сотк\w*|сотн\w*|сотен|сто|ста|
двест[иа]|двухсот|трист[аи]|тр[её]хсот|четырест[аи]|пятьсот|пятисот|шестьсот|семьсот|восемьсот|девятьсот|
\w+стиписят|\w+сотписят|
тысяч\w*|тыщ\w*|косар\w*|косых|штук[иу]?|
миллион\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|пят[её]рк\w*|единичк\w*|полмиллиона|пол|полу|полтор[аы]|пар[уы]|десятк\w*|
полцены|пол\s*цены
"""
WORD_NUM_RE = re.compile(rf"^(?:{''.join(_WORD_NUMS.split())})$", re.I)

_UNITS = r"""
тыс\w*|тыщ\w*|т|тр|т\.р|р|руб\w*|к|кк|млн|млрд|мил|мл|м|миллион\w*|мильон\w*|лям\w*|
₽|\$|€|доллар\w*|бакс\w*|евро|usd|нал|
шт|штук\w*|косар\w*|кос|рэ|тис\w*|тыч|тыр|тч|k|лимон\w*|тсч|тым|ток|ку|миль|мес|месяц\w*|сут\w*|час|кв|куб
"""
UNIT_RE = re.compile(rf"^(?:{''.join(_UNITS.split())})$", re.I)


@dataclass(frozen=True)
class Candidate:
    msg_idx: int
    start: int
    end: int
    text: str
    buyer: bool
    n_tokens: int
    has_digit: bool
    has_unit: bool


def _kind(tok: str) -> str:
    if tok[0].isdigit():
        return "NUM"
    if tok in CONN:
        return "CONN"
    if WORD_NUM_RE.match(tok):
        return "WORD"
    if UNIT_RE.match(tok):
        return "UNIT"
    return "OTHER"


def tokenize(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), _kind(m.group(0))) for m in TOKEN_RE.finditer(text)]


def message_candidates(text: str, msg_idx: int = 0, buyer: bool = True,
                       max_tokens: int = MAX_TOKENS) -> list[Candidate]:
    toks = tokenize(text)
    res = []
    n = len(toks)
    for i in range(n):
        st, _, first_kind = toks[i]
        if first_kind not in ("NUM", "WORD"):
            continue
        has_digit = has_unit = False
        n_content = 0
        for j in range(i, min(n, i + max_tokens)):
            s, e, k = toks[j]
            if k == "OTHER":
                break
            if j > i:
                gap = text[toks[j - 1][1]:s]
                if gap and (gap.strip() or "\n" in gap or len(gap) > 2):
                    break
            if k == "CONN":
                if not (text[s] == "." and toks[j - 1][2] == "UNIT"):
                    continue
            else:
                has_digit |= k == "NUM"
                has_unit |= k == "UNIT"
                n_content += 1
            res.append(Candidate(msg_idx, st, e, text[st:e], buyer, n_content, has_digit, has_unit))
    return res


def dialog_candidates(d: Dialog, buyer_only: bool = False) -> list[Candidate]:
    res = []
    for i, m in enumerate(d.messages):
        if buyer_only and not m.buyer:
            continue
        res.extend(message_candidates(m.text, i, m.buyer))
    return res


def coverage(dialogs: list[Dialog], buyer_only: bool = False) -> dict:
    n_pos = sum(d.has_price for d in dialogs)
    hit = 0
    n_cands, misses = [], []
    for d in dialogs:
        cs = dialog_candidates(d, buyer_only)
        n_cands.append(len(cs))
        if d.has_price:
            if any(c.text == d.target for c in cs):
                hit += 1
            else:
                misses.append(d)
    n_cands.sort()
    return {
        "coverage": hit / max(1, n_pos),
        "n_pos": n_pos,
        "cands_median": n_cands[len(n_cands) // 2],
        "cands_p90": n_cands[int(0.9 * (len(n_cands) - 1))],
        "misses": misses,
    }
