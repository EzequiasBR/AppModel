from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BayesConfig:
    total_numeros: int = 100
    dezenas_por_sorteio: int = 20
    alpha_prior: float = 1.0
    w_freq: float = 0.8
    w_recency: float = 0.1
    w_momentum: float = 0.1
    momentum_decay: float = 0.97


class BayesianAdaptiveLotomania:
    """
    Dirichlet-multinomial online with optional weak features:
    score = w_freq*freq + w_recency*recency + w_momentum*momentum
    """

    def __init__(self, cfg: BayesConfig = BayesConfig()):
        self.cfg = cfg
        self.total_numeros = int(cfg.total_numeros)
        self.t = 0
        self.counts = np.zeros(self.total_numeros, dtype=float)
        self.last_seen = np.full(self.total_numeros, -1, dtype=float)
        self.momentum = np.zeros(self.total_numeros, dtype=float)

    def _validate_rodada(self, rodada: np.ndarray) -> np.ndarray:
        arr = np.asarray(rodada, dtype=float).reshape(-1)
        if arr.size != self.total_numeros:
            raise ValueError(f"Rodada com tamanho {arr.size}, esperado {self.total_numeros}.")
        return (arr > 0).astype(float)

    @staticmethod
    def _normalize_01(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        lo = float(np.min(x))
        hi = float(np.max(x))
        if hi - lo < 1e-12:
            return np.zeros_like(x)
        return (x - lo) / (hi - lo)

    def _posterior_mean(self) -> np.ndarray:
        den = self.cfg.alpha_prior * self.total_numeros + self.cfg.dezenas_por_sorteio * self.t
        return (self.cfg.alpha_prior + self.counts) / (den + 1e-12)

    def partial_fit(self, y_t: np.ndarray) -> None:
        y = self._validate_rodada(y_t)
        self.counts += y
        self.last_seen[y > 0] = self.t
        self.momentum = self.cfg.momentum_decay * self.momentum + (1.0 - self.cfg.momentum_decay) * y
        self.t += 1

    def train_one_step(self, rodada: np.ndarray) -> None:
        self.partial_fit(rodada)

    def predict_scores(self) -> np.ndarray:
        freq = self._posterior_mean()
        if self.t == 0:
            recency = np.zeros(self.total_numeros, dtype=float)
        else:
            delay = self.t - self.last_seen
            delay[self.last_seen < 0] = self.t + 1
            recency = 1.0 / (1.0 + delay)

        freq_n = self._normalize_01(freq)
        rec_n = self._normalize_01(recency)
        mom_n = self._normalize_01(self.momentum)

        w_sum = self.cfg.w_freq + self.cfg.w_recency + self.cfg.w_momentum
        if w_sum <= 0:
            return np.clip(freq_n, 0.0, 1.0)

        score = (
            self.cfg.w_freq * freq_n
            + self.cfg.w_recency * rec_n
            + self.cfg.w_momentum * mom_n
        ) / w_sum
        return np.clip(score, 0.0, 1.0)

    def predict(self, num_previsao: int = 20) -> np.ndarray:
        scores = self.predict_scores()
        k = min(int(num_previsao), self.total_numeros)
        return np.argsort(scores)[-k:]

