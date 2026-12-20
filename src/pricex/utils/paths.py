from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("PRICEX_DATA", ROOT / "data"))
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
CACHE = ROOT / "cache"
