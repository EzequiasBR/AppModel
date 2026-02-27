from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TIIConfig:
    total_numeros: int = 100
    k_memoria: int = 10
    eta1: float = 0.01
    eta2: float = 0.01
    eta3: float = 0.01
    kappa: float = 1.0
    alpha0: float = 0.1
    beta0: float = 0.1
    gamma0: float = 0.1
    partition_edges: tuple[float, ...] = (-float("inf"), 0.5, float("inf"))
    clip_output: bool = True


class TIISuperOrganismo:
    """
    Discrete deterministic nonlinear map with finite memory:

    Y_{t+1} = alpha_t*v_t + beta_t*v_t^2 + gamma_t*v_t^2*exp(-kappa*H(S_t))
    """

    def __init__(self, cfg: TIIConfig = TIIConfig()):
        self.cfg = cfg
        self.total_numeros = int(cfg.total_numeros)
        self.k = int(cfg.k_memoria)
        self.eta1 = float(cfg.eta1)
        self.eta2 = float(cfg.eta2)
        self.eta3 = float(cfg.eta3)
        self.kappa = float(cfg.kappa)
        self.clip_output = bool(cfg.clip_output)

        if self.k < 2:
            raise ValueError("k_memoria deve ser >= 2.")

        self.partition_edges = np.asarray(cfg.partition_edges, dtype=float)
        if self.partition_edges.ndim != 1 or self.partition_edges.size < 3:
            raise ValueError("partition_edges deve ter ao menos 3 pontos.")
        if not np.all(np.diff(self.partition_edges) > 0):
            raise ValueError("partition_edges deve ser estritamente crescente.")

        self.alpha = np.full(self.total_numeros, float(cfg.alpha0), dtype=float)
        self.beta = np.full(self.total_numeros, float(cfg.beta0), dtype=float)
        self.gamma = np.full(self.total_numeros, float(cfg.gamma0), dtype=float)

        self.frequency = np.zeros(self.total_numeros, dtype=float)
        self.sequence_memory: list[np.ndarray] = []
        self._recent: deque[np.ndarray] = deque(maxlen=self.k + 1)
        self.last_entropy = np.zeros(self.total_numeros, dtype=float)
        self._is_default_binary_partition = np.array_equal(
            self.partition_edges, np.array([-np.inf, 0.5, np.inf], dtype=float)
        )

    def _validate_rodada(self, rodada: np.ndarray) -> np.ndarray:
        arr = np.asarray(rodada, dtype=float).reshape(-1)
        if arr.size != self.total_numeros:
            raise ValueError(f"Rodada com tamanho {arr.size}, esperado {self.total_numeros}.")
        return (arr > 0).astype(float)

    def _window_s_t(self) -> np.ndarray:
        if len(self._recent) == 0:
            return np.zeros((self.k, self.total_numeros), dtype=float)

        hist = np.vstack(self._recent).astype(float)
        if hist.shape[0] >= self.k:
            return hist[-self.k :, :]

        pad_rows = self.k - hist.shape[0]
        pad = np.repeat(hist[0:1, :], pad_rows, axis=0)
        return np.vstack([pad, hist])

    def _v_t(self) -> np.ndarray:
        if len(self._recent) == 0:
            return np.zeros(self.total_numeros, dtype=float)

        hist = np.vstack(self._recent).astype(float)
        if hist.shape[0] >= self.k + 1:
            return np.mean(hist[-(self.k + 1) : -1, :], axis=0)
        return np.mean(self._window_s_t(), axis=0)

    def _entropy_from_window(self, w: np.ndarray) -> float:
        counts, _ = np.histogram(w, bins=self.partition_edges)
        p = counts.astype(float) / float(len(w))
        p = p[p > 0]
        if p.size == 0:
            return 0.0
        return float(-np.sum(p * np.log(p)))

    def _entropy_vector(self, s_t: np.ndarray) -> np.ndarray:
        if self._is_default_binary_partition:
            p1 = np.mean(s_t > 0.5, axis=0).astype(float)
            p0 = 1.0 - p1
            ent = np.zeros_like(p1)
            m0 = p0 > 0
            m1 = p1 > 0
            ent[m0] -= p0[m0] * np.log(p0[m0])
            ent[m1] -= p1[m1] * np.log(p1[m1])
            return ent

        return np.array(
            [self._entropy_from_window(s_t[:, i]) for i in range(self.total_numeros)],
            dtype=float,
        )

    def _adapt_coefficients(self) -> None:
        s_t = self._window_s_t()
        var_s = np.var(s_t, axis=0)
        mean_s = np.mean(s_t, axis=0)
        ent_s = self._entropy_vector(s_t)

        self.alpha = self.alpha + self.eta1 * var_s
        self.beta = self.beta + self.eta2 * mean_s
        self.gamma = self.gamma + self.eta3 * ent_s
        self.last_entropy = ent_s

    def _next_y(self) -> np.ndarray:
        s_t = self._window_s_t()
        h_t = self._entropy_vector(s_t)
        v_t = self._v_t()
        y_next = (
            self.alpha * v_t
            + self.beta * (v_t**2)
            + self.gamma * (v_t**2) * np.exp(-self.kappa * h_t)
        )
        if self.clip_output:
            y_next = np.clip(y_next, 0.0, 1.0)
        return y_next

    def partial_fit(self, y_t: np.ndarray) -> None:
        rodada_vec = self._validate_rodada(y_t)
        self.sequence_memory.append(rodada_vec)
        self._recent.append(rodada_vec)
        self.frequency += rodada_vec
        self._adapt_coefficients()

    def train_one_step(self, rodada: np.ndarray) -> None:
        self.partial_fit(rodada)

    def predict_scores(self) -> np.ndarray:
        return self._next_y()

    def predict(self, num_previsao: int = 10) -> np.ndarray:
        num_previsao = int(num_previsao)
        if num_previsao <= 0:
            return np.array([], dtype=int)
        scores = self.predict_scores()
        k = min(num_previsao, self.total_numeros)
        return np.argsort(scores)[-k:]

    def step_autonomo(self) -> np.ndarray:
        y_next = self._next_y()
        self.sequence_memory.append(y_next.copy())
        self._recent.append(y_next.copy())
        self.frequency += y_next
        self._adapt_coefficients()
        return y_next

    def get_state_vector(self, numero_idx: int) -> np.ndarray:
        i = int(numero_idx)
        if i < 0 or i >= self.total_numeros:
            raise IndexError("numero_idx fora do intervalo.")

        s_t = self._window_s_t()[:, i]
        y_desc = s_t[::-1]
        return np.concatenate([y_desc, [self.alpha[i], self.beta[i], self.gamma[i]]])

