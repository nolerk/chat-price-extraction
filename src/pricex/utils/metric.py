from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .data import NONE, VERTICALS, Dialog


@dataclass
class VerticalScore:
    P: int = 0
    T: int = 0
    C: int = 0
    fp: int = 0
    fn: int = 0
    wrong: int = 0

    @property
    def f1(self) -> float:
        return 2 * self.C / (self.P + self.T) if self.P + self.T else 0.0


def score(preds: dict[str, str], dialogs: list[Dialog]) -> dict[str, VerticalScore]:
    out = {v: VerticalScore() for v in VERTICALS}
    for d in dialogs:
        p = preds.get(d.chat_id, NONE)
        t = d.target
        s = out.setdefault(d.vertical, VerticalScore())
        if p != NONE:
            s.P += 1
        if t != NONE:
            s.T += 1
        if p != NONE and t != NONE:
            if p == t:
                s.C += 1
            else:
                s.wrong += 1
        elif p != NONE:
            s.fp += 1
        elif t != NONE:
            s.fn += 1
    return out


def macro_f1(scores: dict[str, VerticalScore]) -> float:
    present = [s for s in scores.values() if s.T > 0]
    return sum(s.f1 for s in present) / len(present) if present else 0.0


def report(preds: dict[str, str], dialogs: list[Dialog], name: str = "") -> float:
    sc = score(preds, dialogs)
    m = macro_f1(sc)
    head = f"{name:<24s}" if name else ""
    print(f"{head}macro-F1 = {m:.4f}")
    print(f"  {'vertical':<10s} {'F1':>6s} {'P':>5s} {'T':>5s} {'C':>5s} {'FP':>5s} {'FN':>5s} {'wrong':>5s}")
    for v, s in sc.items():
        if s.T or s.P:
            print(f"  {v:<10s} {s.f1:6.3f} {s.P:5d} {s.T:5d} {s.C:5d} {s.fp:5d} {s.fn:5d} {s.wrong:5d}")
    return m


def error_kinds(preds: dict[str, str], dialogs: list[Dialog]) -> Counter:
    c = Counter()
    for d in dialogs:
        p, t = preds.get(d.chat_id, NONE), d.target
        if p == t:
            c["ok"] += 1
        elif t == NONE:
            c["fp"] += 1
        elif p == NONE:
            c["fn"] += 1
        elif p.strip() == t.strip() or t in p or p in t:
            c["boundary"] += 1
        else:
            c["other_number"] += 1
    return c
