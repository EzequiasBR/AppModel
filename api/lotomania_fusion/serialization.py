from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pickle
import time


def save_model(model: Any, path: str | Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "meta": {} if meta is None else dict(meta),
        "saved_at_unix": time.time(),
    }
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)


def load_model(path: str | Path) -> tuple[Any, dict]:
    path = Path(path)
    with open(path, "rb") as fh:
        payload = pickle.load(fh)
    return payload["model"], payload.get("meta", {})


def dataclass_to_dict(x: Any) -> dict:
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, dict):
        return dict(x)
    try:
        return dict(x)
    except Exception as exc:
        raise TypeError("Objeto nao convertivel para dict.") from exc

