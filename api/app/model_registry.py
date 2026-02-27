from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.selection import BalanceResult, select_balanced_numbers
from lotomania_fusion.serialization import load_model


@dataclass
class LoadedModel:
    rank: int
    name: str
    path: Path
    model: Any
    metrics: dict[str, Any] | None


class ModelRegistry:
    def __init__(self, models: list[LoadedModel]):
        if len(models) != 3:
            raise ValueError("Expected exactly 3 loaded models (rank1/2/3).")
        self._models = sorted(models, key=lambda m: m.rank)
        self._by_rank = {m.rank: m for m in self._models}
        for rank in (1, 2, 3):
            if rank not in self._by_rank:
                raise ValueError(f"Missing required model rank{rank}.")

    @classmethod
    def from_artifacts(cls, models_dir: Path, leaderboard_path: Path) -> "ModelRegistry":
        leaderboard_metrics: dict[int, dict[str, Any]] = {}
        if leaderboard_path.exists():
            raw = json.loads(leaderboard_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for entry in raw:
                    try:
                        rank = int(entry.get("rank"))
                    except Exception:
                        continue
                    if rank in (1, 2, 3):
                        metrics = entry.get("metrics")
                        leaderboard_metrics[rank] = metrics if isinstance(metrics, dict) else None

        loaded: list[LoadedModel] = []
        for rank in (1, 2, 3):
            name = f"fusion_advanced_rank{rank}.pkl"
            path = models_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Model not found: {path}")
            model, _meta = load_model(path)
            loaded.append(
                LoadedModel(
                    rank=rank,
                    name=name,
                    path=path,
                    model=model,
                    metrics=leaderboard_metrics.get(rank),
                )
            )
        return cls(loaded)

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "name": m.name,
                "rank": m.rank,
                "path": str(Path("models") / "advanced" / m.name),
                "metrics": m.metrics,
            }
            for m in self._models
        ]

    @staticmethod
    def _normalize_scores(raw_scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw_scores, dtype=float).reshape(-1)
        if scores.size != 100:
            raise ValueError(f"Model returned {scores.size} scores. Expected 100.")
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        scores = np.clip(scores, 0.0, None)
        if float(np.sum(scores)) <= 0.0:
            scores = np.ones_like(scores)
        return scores / float(np.sum(scores))

    def _ensemble_scores(self) -> tuple[np.ndarray, dict[str, float]]:
        weights = {1: settings.model_weights[0], 2: settings.model_weights[1], 3: settings.model_weights[2]}
        ensemble = np.zeros(100, dtype=float)
        contrib: dict[str, float] = {}
        for rank in (1, 2, 3):
            model = self._by_rank[rank]
            model_scores = self._normalize_scores(model.model.predict_scores())
            weight = float(weights[rank])
            ensemble += weight * model_scores
            contrib[f"rank{rank}"] = weight
        return ensemble, contrib

    def predict(self, *, seed: int, mode: str, numbers_per_game: int) -> dict[str, Any]:
        if numbers_per_game != 50:
            raise ValueError("numbersPerGame must be exactly 50 in v1.")
        ensemble_scores, contrib = self._ensemble_scores()
        result: BalanceResult = select_balanced_numbers(ensemble_scores, seed=seed, mode=mode)
        return {
            "numbers": result.numbers,
            "evenCount": result.even_count,
            "oddCount": result.odd_count,
            "source": settings.source,
            "modelContrib": contrib,
        }

