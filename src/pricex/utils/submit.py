from __future__ import annotations

import csv
from pathlib import Path

from .data import NONE, Dialog

HEADER = ("chat_id", "target_price")


def write(preds: dict[str, str], dialogs: list[Dialog], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(HEADER)
        for d in dialogs:
            if d.chat_id in seen:
                continue
            seen.add(d.chat_id)
            p = preds.get(d.chat_id) or NONE
            w.writerow((d.chat_id, p))
    validate(path, dialogs)


def read(path: str | Path) -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return {row["chat_id"]: row["target_price"] for row in r}


def validate(path: str | Path, dialogs: list[Dialog]) -> None:
    preds = read(path)
    ids = {d.chat_id for d in dialogs}
    missing = ids - preds.keys()
    extra = preds.keys() - ids
    empty = [k for k, v in preds.items() if v == ""]
    assert not missing, f"нет предсказаний для {len(missing)} chat_id"
    assert not extra, f"лишние chat_id: {len(extra)}"
    assert not empty, f"пустые значения: {len(empty)}"
    for v in preds.values():
        assert v == NONE or v == v.strip("\r\n"), "перевод строки внутри цены"
