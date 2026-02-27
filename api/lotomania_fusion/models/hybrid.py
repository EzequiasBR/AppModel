from __future__ import annotations

import numpy as np

from .nn import DeepNeuralTIISuperOrganismo, NNConfig
from .tii import TIIConfig, TIISuperOrganismo


class HybridTIISuperOrganismo:
    """Combine TIISuperOrganismo and NN by weighted score averaging."""

    def __init__(
        self,
        total_numeros: int = 100,
        lr: float = 0.001,
        peso_nn: float = 0.6,
        nn_cfg: NNConfig | None = None,
        tii_cfg: TIIConfig | None = None,
        **tii_kwargs,
    ):
        self.total_numeros = int(total_numeros)
        self.peso_nn = float(peso_nn)
        self.peso_tii = 1.0 - self.peso_nn

        if nn_cfg is None:
            nn_cfg = NNConfig(total_numeros=self.total_numeros, lr=float(lr))
        if tii_cfg is None:
            tii_cfg = TIIConfig(total_numeros=self.total_numeros, **tii_kwargs)

        self.nn = DeepNeuralTIISuperOrganismo(cfg=nn_cfg)
        self.tii = TIISuperOrganismo(cfg=tii_cfg)

    def partial_fit(self, rodada: np.ndarray) -> None:
        self.nn.partial_fit(rodada)
        self.tii.partial_fit(rodada)

    def train_one_step(self, rodada: np.ndarray) -> None:
        self.partial_fit(rodada)

    def update_weights(self, rodada_real: np.ndarray) -> None:
        self.nn.update_supervised(rodada_real)

    def predict_scores(self) -> np.ndarray:
        s_nn = self.nn.predict_scores()
        s_tii = self.tii.predict_scores()
        return np.clip(self.peso_nn * s_nn + self.peso_tii * s_tii, 0.0, 1.0)

    def predict(self, num_previsao: int = 10) -> np.ndarray:
        scores = self.predict_scores()
        k = min(int(num_previsao), self.total_numeros)
        return np.argsort(scores)[-k:]

