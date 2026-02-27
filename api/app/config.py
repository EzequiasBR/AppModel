from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = "Lotomodel IA API"
    app_version: str = "1.0.0"
    source: str = "ensemble_rank123"
    model_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)

    @property
    def base_dir(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def models_dir(self) -> Path:
        return Path(os.getenv("LOTO_MODELS_DIR", self.base_dir / "models" / "advanced"))

    @property
    def leaderboard_path(self) -> Path:
        return Path(
            os.getenv(
                "LOTO_LEADERBOARD_PATH",
                self.models_dir / "fusion_advanced_leaderboard.json",
            )
        )


settings = Settings()

