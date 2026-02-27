from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictMode(str, Enum):
    predictive = "predictive"
    explore = "explore"


class PredictRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    seed: int = Field(default_factory=lambda: int(datetime.now(tz=timezone.utc).timestamp()))
    mode: PredictMode = PredictMode.predictive
    numbers_per_game: int = Field(50, alias="numbersPerGame")

    @field_validator("numbers_per_game")
    @classmethod
    def validate_numbers_per_game(cls, value: int) -> int:
        if value != 50:
            raise ValueError("numbersPerGame must be exactly 50 in v1.")
        return value


class ModelInfoResponse(BaseModel):
    name: str
    rank: int
    path: str
    metrics: dict[str, Any] | None = None


class ModelsResponse(BaseModel):
    models: list[ModelInfoResponse]


class PredictResponse(BaseModel):
    numbers: list[int]
    evenCount: int
    oddCount: int
    source: str
    modelContrib: dict[str, float]
    generatedAt: str

