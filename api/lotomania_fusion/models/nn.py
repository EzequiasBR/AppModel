from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NNConfig:
    total_numeros: int = 100
    lr: float = 0.001
    l2: float = 0.001
    h1: int = 64
    h2: int = 32
    h3: int = 16


class DeepNeuralTIISuperOrganismo:
    """Shallow MLP trained online for next-round binary targets."""

    def __init__(self, cfg: NNConfig = NNConfig()):
        self.cfg = cfg
        self.total_numeros = int(cfg.total_numeros)
        self.lr = float(cfg.lr)

        self.frequency = np.zeros(self.total_numeros, dtype=float)
        self.sequence_memory: list[np.ndarray] = []
        self.current_step = -1
        self.last_seen = np.full(self.total_numeros, -1, dtype=float)

        self.input_size = 10
        h1, h2, h3 = int(cfg.h1), int(cfg.h2), int(cfg.h3)

        def xavier(in_dim: int, out_dim: int) -> np.ndarray:
            limit = np.sqrt(6.0 / (in_dim + out_dim))
            return np.random.uniform(-limit, limit, (in_dim, out_dim))

        self.W1 = xavier(self.input_size, h1)
        self.b1 = np.zeros(h1)
        self.W2 = xavier(h1, h2)
        self.b2 = np.zeros(h2)
        self.W3 = xavier(h2, h3)
        self.b3 = np.zeros(h3)
        self.W4 = xavier(h3, 1)
        self.b4 = np.zeros(1)

        self._init_adam()

    def _init_adam(self) -> None:
        self.t_adam = 0
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.W4, self.b4]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def partial_fit(self, y_t: np.ndarray) -> None:
        self.current_step += 1
        y = np.asarray(y_t, dtype=float).reshape(-1)
        if y.size != self.total_numeros:
            raise ValueError(f"Rodada com tamanho {y.size}, esperado {self.total_numeros}.")
        indices = np.where(y > 0.5)[0]
        self.sequence_memory.append(indices)
        self.frequency[indices] += 1.0
        self.last_seen[indices] = self.current_step

    def train_one_step(self, rodada: np.ndarray) -> None:
        self.partial_fit(rodada)

    def _build_features(self) -> np.ndarray:
        freq_total = self.frequency.sum()
        freq_norm = self.frequency / freq_total if freq_total > 0 else np.zeros(self.total_numeros)

        v = np.arange(self.total_numeros)
        v_norm = v / max(1, (self.total_numeros - 1))
        v2 = v_norm**2

        recencia = np.zeros(self.total_numeros)
        if self.sequence_memory:
            recencia[self.sequence_memory[-1]] = 1.0

        ewma = 0.2 * self.frequency
        ewma_norm = ewma / (ewma.sum() + 1e-8)

        taxa_retorno = np.zeros(self.total_numeros, dtype=float)
        if self.current_step >= 0:
            rodada_atual = self.current_step + 1
            taxa_retorno = rodada_atual - self.last_seen
            taxa_retorno[self.last_seen == -1] = 0.0
            taxa_retorno /= (rodada_atual + 1e-8)

        x = np.vstack(
            [
                freq_norm,
                v_norm,
                v2,
                recencia,
                ewma_norm,
                taxa_retorno,
                freq_norm * recencia,
                v_norm * freq_norm,
                v2 * recencia,
                np.sqrt(freq_norm + 1e-8),
            ]
        ).T
        return x.astype(float, copy=False)

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _relu_deriv(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = x @ self.W1 + self.b1
        a1 = self._relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = self._relu(z2)
        z3 = a2 @ self.W3 + self.b3
        a3 = self._relu(z3)
        z4 = a3 @ self.W4 + self.b4
        out = 1.0 / (1.0 + np.exp(-z4))
        return out.flatten(), (x, z1, a1, z2, a2, z3, a3)

    def _adam_update(self, grads: list[np.ndarray]) -> None:
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.t_adam += 1
        t = self.t_adam

        for i, (param, grad) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grad
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * (grad**2)

            m_hat = self.m[i] / (1.0 - beta1**t)
            v_hat = self.v[i] / (1.0 - beta2**t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def update_supervised(self, y_true_next: np.ndarray) -> None:
        y_true = np.asarray(y_true_next, dtype=float).reshape(-1)
        if y_true.size != self.total_numeros:
            raise ValueError(f"y_true_next com tamanho {y_true.size}, esperado {self.total_numeros}.")

        x = self._build_features()
        y_pred, cache = self.forward(x)
        xc, z1, a1, z2, a2, z3, a3 = cache
        m = self.total_numeros

        error = (y_pred - y_true).reshape(-1, 1)
        dW4 = a3.T @ error / m
        db4 = np.mean(error, axis=0)

        da3 = error @ self.W4.T
        dz3 = da3 * self._relu_deriv(z3)
        dW3 = a2.T @ dz3 / m
        db3 = np.mean(dz3, axis=0)

        da2 = dz3 @ self.W3.T
        dz2 = da2 * self._relu_deriv(z2)
        dW2 = a1.T @ dz2 / m
        db2 = np.mean(dz2, axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * self._relu_deriv(z1)
        dW1 = xc.T @ dz1 / m
        db1 = np.mean(dz1, axis=0)

        l2 = float(self.cfg.l2)
        grads = [
            dW1 + l2 * self.W1,
            db1,
            dW2 + l2 * self.W2,
            db2,
            dW3 + l2 * self.W3,
            db3,
            dW4 + l2 * self.W4,
            db4,
        ]
        self._adam_update(grads)

    def update_weights(self, rodada_real: np.ndarray) -> None:
        self.update_supervised(rodada_real)

    def predict_scores(self) -> np.ndarray:
        x = self._build_features()
        scores, _ = self.forward(x)
        return np.clip(scores, 0.0, 1.0)

    def predict(self, num_previsao: int = 10) -> np.ndarray:
        num_previsao = int(num_previsao)
        if num_previsao <= 0:
            return np.array([], dtype=int)
        scores = self.predict_scores()
        k = min(num_previsao, self.total_numeros)
        return np.argsort(scores)[-k:]

