from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import SGDClassifier

from ..features import build_meta_features
from .bayes import BayesConfig, BayesianAdaptiveLotomania
from .nn import DeepNeuralTIISuperOrganismo, NNConfig
from .tii import TIIConfig, TIISuperOrganismo


@dataclass(frozen=True)
class FusionConfig:
    total_numeros: int = 100
    dezenas_por_sorteio: int = 20
    meta_alpha: float = 1e-4
    lambda_meta: float = 0.7
    w_bayes: float = 0.34
    w_tii: float = 0.33
    w_nn: float = 0.33
    random_state: int = 42


class FusionLotomaniaModel:
    """Fusion model with Bayes + TII + NN and online stacking meta-model."""

    def __init__(self, cfg: FusionConfig = FusionConfig()):
        self.cfg = cfg
        self.total_numeros = int(cfg.total_numeros)
        self.dezenas_por_sorteio = int(cfg.dezenas_por_sorteio)

        self.bayes = BayesianAdaptiveLotomania(
            BayesConfig(
                total_numeros=self.total_numeros,
                dezenas_por_sorteio=self.dezenas_por_sorteio,
            )
        )
        self.tii = TIISuperOrganismo(TIIConfig(total_numeros=self.total_numeros))
        self.nn = DeepNeuralTIISuperOrganismo(NNConfig(total_numeros=self.total_numeros))

        self.meta = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=float(cfg.meta_alpha),
            random_state=int(cfg.random_state),
        )
        self._meta_is_fitted = False
        self.seen_steps = 0

    def _validate_round(self, y_t: np.ndarray) -> np.ndarray:
        y = np.asarray(y_t, dtype=float).reshape(-1)
        if y.size != self.total_numeros:
            raise ValueError(f"Rodada com tamanho {y.size}, esperado {self.total_numeros}.")
        return y

    def partial_fit(self, y_t: np.ndarray) -> None:
        y = self._validate_round(y_t)
        self.bayes.partial_fit(y)
        self.tii.partial_fit(y)
        self.nn.partial_fit(y)
        self.seen_steps += 1

    def train_one_step(self, rodada: np.ndarray) -> None:
        self.partial_fit(rodada)

    def _base_scores(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sb = self.bayes.predict_scores()
        st = self.tii.predict_scores()
        sn = self.nn.predict_scores()
        return sb, st, sn

    def _fallback_scores(self, sb: np.ndarray, st: np.ndarray, sn: np.ndarray) -> np.ndarray:
        w = np.array([self.cfg.w_bayes, self.cfg.w_tii, self.cfg.w_nn], dtype=float)
        if np.sum(w) <= 0.0:
            w = np.ones(3, dtype=float)
        w = w / np.sum(w)
        out = w[0] * sb + w[1] * st + w[2] * sn
        return np.clip(out, 0.0, 1.0)

    def _meta_prob(self, z: np.ndarray) -> np.ndarray:
        try:
            p = self.meta.predict_proba(z)[:, 1]
        except Exception:
            logits = np.asarray(self.meta.decision_function(z), dtype=float).reshape(-1)
            p = 1.0 / (1.0 + np.exp(-logits))
        return np.clip(p, 0.0, 1.0)

    def fit_full(self, x: np.ndarray, verbose: bool = False) -> None:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("X deve ser matriz 2D (rodadas x numeros).")
        if x.shape[1] != self.total_numeros:
            raise ValueError(f"X possui {x.shape[1]} colunas; esperado {self.total_numeros}.")
        if x.shape[0] < 1:
            raise ValueError("X precisa de ao menos 1 rodada.")

        total = int(x.shape[0])
        for t in range(total - 1):
            self.partial_fit(x[t])
            sb, st, sn = self._base_scores()

            self.nn.update_supervised(x[t + 1])
            z = build_meta_features(sb, st, sn)
            ybin = (x[t + 1] > 0.5).astype(int)
            if not self._meta_is_fitted:
                self.meta.partial_fit(z, ybin, classes=np.array([0, 1], dtype=int))
                self._meta_is_fitted = True
            else:
                self.meta.partial_fit(z, ybin)

            if verbose and ((t + 1) % 300 == 0):
                print(f"[fit_full] processado ate t={t}")

        self.partial_fit(x[-1])

    def fit_incremental(self, x: np.ndarray, start: int = 0, verbose: bool = False) -> None:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("X deve ser matriz 2D (rodadas x numeros).")
        if x.shape[1] != self.total_numeros:
            raise ValueError(f"X possui {x.shape[1]} colunas; esperado {self.total_numeros}.")
        if x.shape[0] < 1:
            raise ValueError("X precisa de ao menos 1 rodada.")

        start = int(max(0, start))
        total = int(x.shape[0])
        if start >= total:
            return

        if start >= total - 1:
            self.partial_fit(x[-1])
            return

        for t in range(start, total - 1):
            self.partial_fit(x[t])
            sb, st, sn = self._base_scores()
            self.nn.update_supervised(x[t + 1])
            z = build_meta_features(sb, st, sn)
            ybin = (x[t + 1] > 0.5).astype(int)

            if not self._meta_is_fitted:
                self.meta.partial_fit(z, ybin, classes=np.array([0, 1], dtype=int))
                self._meta_is_fitted = True
            else:
                self.meta.partial_fit(z, ybin)

            if verbose and (((t - start + 1) % 300) == 0):
                print(f"[fit_incremental] processado ate t={t}")

        self.partial_fit(x[-1])

    def predict_scores(self) -> np.ndarray:
        sb, st, sn = self._base_scores()
        fallback = self._fallback_scores(sb, st, sn)
        if not self._meta_is_fitted:
            return fallback

        z = build_meta_features(sb, st, sn)
        p_meta = self._meta_prob(z)
        out = float(self.cfg.lambda_meta) * p_meta + (1.0 - float(self.cfg.lambda_meta)) * fallback
        return np.clip(out, 0.0, 1.0)

    def predict_topk(self, k: int = 20) -> np.ndarray:
        scores = self.predict_scores()
        k = int(max(1, min(int(k), self.total_numeros)))
        return np.argsort(scores)[-k:]

    def predict(self, num_previsao: int = 20) -> np.ndarray:
        return self.predict_topk(k=int(num_previsao))

    def generate_games(
        self,
        num_jogos: int,
        numeros_por_jogo: int,
        seed: int = 42,
        noise: float = 0.002,
    ) -> tuple[list[list[int]], np.ndarray]:
        scores = np.asarray(self.predict_scores(), dtype=float).reshape(-1)
        total_numeros = int(scores.size)
        numeros_por_jogo = int(numeros_por_jogo)
        num_jogos = int(num_jogos)

        if numeros_por_jogo <= 0 or numeros_por_jogo > total_numeros:
            raise ValueError("numeros_por_jogo invalido.")
        if num_jogos <= 0:
            raise ValueError("num_jogos deve ser > 0.")

        scores = np.clip(scores, 0.0, None)
        if np.all(scores <= 0):
            scores = np.ones_like(scores)
        base_probs = scores / np.sum(scores)

        rng = np.random.default_rng(int(seed))
        jogos: list[list[int]] = []

        top = np.sort(np.argsort(scores)[-numeros_por_jogo:])
        jogos.append(top.astype(int).tolist())

        for _ in range(num_jogos - 1):
            pert = base_probs + rng.normal(0.0, float(noise), size=base_probs.size)
            pert = np.clip(pert, 1e-12, None)
            pert = pert / np.sum(pert)
            chosen = np.sort(
                rng.choice(total_numeros, size=numeros_por_jogo, replace=False, p=pert)
            )
            jogos.append(chosen.astype(int).tolist())

        return jogos, scores

