from __future__ import annotations

import os
import re
import sys

CHOICES = "auto | cpu | cuda | cuda:0 | cuda:0,1"
_IDS = re.compile(r"^\d+(,\d+)*$")


def configure(spec: str | None) -> str:
    spec = (spec or "auto").strip().lower().replace(" ", "")
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        raise RuntimeError("CUDA уже инициализирована: устройство нужно выбрать до первого обращения к GPU")
    ids = None
    if spec.startswith("cuda:"):
        ids = spec[len("cuda:"):]
        parts = ids.split(",")
        if not _IDS.match(ids) or len(set(parts)) != len(parts):
            raise ValueError(f"неверный список карт {ids!r}: нужны номера через запятую без повторов, например cuda:0,1")
        os.environ["CUDA_VISIBLE_DEVICES"] = ids
        spec = "cuda"
    elif spec == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif spec not in ("auto", "cuda"):
        raise ValueError(f"неизвестное устройство {spec!r}, ожидается {CHOICES}")
    os.environ["PRICEX_DEVICE"] = spec
    if ids is None:
        os.environ.pop("PRICEX_GPU_IDS", None)
    else:
        os.environ["PRICEX_GPU_IDS"] = ids
    return spec


def requested() -> str:
    return os.environ.get("PRICEX_DEVICE", "auto")


def check_count(found: int, who: str) -> None:
    ids = os.environ.get("PRICEX_GPU_IDS")
    if requested() != "cuda":
        return
    if found == 0:
        raise RuntimeError(f"--device cuda: {who} не видит ни одной GPU; запустите scripts/devices.py или выберите --device cpu")
    if ids and found != len(ids.split(",")):
        raise RuntimeError(f"запрошены карты {ids}, а {who} видит {found}: проверьте номера в nvidia-smi")


def is_cuda() -> bool:
    if requested() == "cpu":
        return False
    import torch

    available = torch.cuda.is_available()
    check_count(torch.cuda.device_count() if available else 0, "torch")
    return available


def get() -> str:
    return "cuda" if is_cuda() else "cpu"


def n_gpus() -> int:
    import torch

    return torch.cuda.device_count() if is_cuda() else 0


def report() -> None:
    print("запрошено:", requested(), "| CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES", "<не задано>"))
    try:
        import torch
    except ImportError:
        print("torch не установлен: нейросети недоступны (uv sync --all-groups)")
    else:
        print(f"torch {torch.__version__}, сборка CUDA {torch.version.cuda}, видно GPU: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            x = torch.ones(256, 256, device=f"cuda:{i}")
            ok = float((x @ x).sum()) == 256 ** 3
            print(f"  cuda:{i} {p.name}, {p.total_memory / 2 ** 30:.1f} ГБ, тест умножения: {'ok' if ok else 'ОШИБКА'}")
        try:
            print("устройство для нейросетей:", get())
        except RuntimeError as e:
            print("ОШИБКА:", e)
    from catboost.utils import get_gpu_device_count

    print("CatBoost видит GPU:", get_gpu_device_count(), "(используются только при --device cuda…)")
