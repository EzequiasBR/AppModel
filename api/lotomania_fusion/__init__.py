"""Public API for lotomania_fusion."""

from .base import DatasetInfo, OnlineModel
from .io import (
    XlsxLoadConfig,
    carregar_dados_binarios,
    carregar_dados_binarios_lotomania_oficial,
    load_lotomania_xlsx,
)
from .features import build_meta_features
from .metrics import auc_score, brier_score, hits_at_k, log_loss_binary
from .serialization import dataclass_to_dict, load_model, save_model
from .advanced_training import (
    AdvancedSearchSpace,
    RobustChallengeConfig,
    apply_challenge_retraining,
    benchmark_fusion_walkforward_robust,
    train_fusion_advanced,
)
from .models.bayes import BayesConfig, BayesianAdaptiveLotomania
from .models.fusion import FusionConfig, FusionLotomaniaModel
from .models.hybrid import HybridTIISuperOrganismo
from .models.nn import DeepNeuralTIISuperOrganismo, NNConfig
from .models.tii import TIIConfig, TIISuperOrganismo

__all__ = [
    "DatasetInfo",
    "OnlineModel",
    "XlsxLoadConfig",
    "load_lotomania_xlsx",
    "carregar_dados_binarios_lotomania_oficial",
    "carregar_dados_binarios",
    "build_meta_features",
    "log_loss_binary",
    "brier_score",
    "auc_score",
    "hits_at_k",
    "save_model",
    "load_model",
    "dataclass_to_dict",
    "AdvancedSearchSpace",
    "RobustChallengeConfig",
    "train_fusion_advanced",
    "apply_challenge_retraining",
    "benchmark_fusion_walkforward_robust",
    "BayesConfig",
    "BayesianAdaptiveLotomania",
    "TIIConfig",
    "TIISuperOrganismo",
    "NNConfig",
    "DeepNeuralTIISuperOrganismo",
    "HybridTIISuperOrganismo",
    "FusionConfig",
    "FusionLotomaniaModel",
]
