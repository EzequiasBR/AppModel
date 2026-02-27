from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class OnlineModel(Protocol):
    total_numeros: int

    def partial_fit(self, y_t: np.ndarray) -> None:
        ...

    def predict_scores(self) -> np.ndarray:
        ...


@dataclass(frozen=True)
class DatasetInfo:
    total_numeros: int = 100
    dezenas_por_sorteio: int = 20

