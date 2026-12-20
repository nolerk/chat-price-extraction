from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"

from .paths import DATA_DIR


@dataclass
class Message:
    buyer: bool
    text: str


@dataclass
class Dialog:
    chat_id: str
    vertical: str
    messages: list[Message]
    target: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def has_price(self) -> bool:
        return self.target is not None and self.target != NONE


def parse_payload(payload: str) -> list[Message]:
    return [Message(buyer=not m["side"], text=m["text"]) for m in json.loads(payload)]


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    if "target" not in df.columns:
        return df.drop_duplicates("chat_id")
    df = df.drop_duplicates()
    conflict = df["chat_id"].duplicated(keep=False)
    return df[~conflict].reset_index(drop=True)


def load_df(split: str, data_dir: str | Path | None = None, dedup: bool = True) -> pd.DataFrame:
    df = read_csv(Path(data_dir or DATA_DIR) / f"{split}.csv")
    return deduplicate(df) if dedup else df


def to_dialogs(df: pd.DataFrame) -> list[Dialog]:
    has_t = "target" in df.columns
    return [
        Dialog(
            chat_id=r.chat_id,
            vertical=r.vertical,
            messages=parse_payload(r.payload),
            target=r.target if has_t else None,
        )
        for r in df.itertuples(index=False)
    ]


def load(split: str, data_dir: str | Path | None = None, dedup: bool = True) -> list[Dialog]:
    if split == "trainval":
        return load("train", data_dir, dedup) + load("val", data_dir, dedup)
    return to_dialogs(load_df(split, data_dir, dedup))


DEBUG_SIZES = {"train": 300, "val": 200, "test": 100}


def load_split(split: str, debug: bool = False) -> list[Dialog]:
    ds = load(split)
    return ds[:DEBUG_SIZES[split]] if debug else ds


BUYER_TAG, SELLER_TAG = "[B]", "[S]"


def render(d: Dialog, sep: str = "\n", max_chars: int | None = None) -> tuple[str, list[int]]:
    parts, offsets, pos = [], [], 0
    for m in d.messages:
        prefix = (BUYER_TAG if m.buyer else SELLER_TAG) + " "
        offsets.append(pos + len(prefix))
        chunk = prefix + m.text
        parts.append(chunk)
        pos += len(chunk) + len(sep)
    text = sep.join(parts)
    if max_chars is not None:
        text = text[:max_chars]
    return text, offsets
