from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_registry import LoadedModel, ModelRegistry


@dataclass
class FakeModel:
    rank: int

    def predict_scores(self) -> np.ndarray:
        base = np.linspace(0.01, 1.0, 100)
        if self.rank == 1:
            return base
        if self.rank == 2:
            return np.roll(base, 3)
        return np.roll(base, 7)


def build_fake_registry() -> ModelRegistry:
    loaded = []
    for rank in (1, 2, 3):
        loaded.append(
            LoadedModel(
                rank=rank,
                name=f"fusion_advanced_rank{rank}.pkl",
                path=Path(f"models/advanced/fusion_advanced_rank{rank}.pkl"),
                model=FakeModel(rank),
                metrics={"mock": rank},
            )
        )
    return ModelRegistry(loaded)


def assert_balanced(numbers: list[int]) -> None:
    assert len(numbers) == 50
    assert len(set(numbers)) == 50
    assert min(numbers) >= 0
    assert max(numbers) <= 99
    even_count = sum(1 for n in numbers if n % 2 == 0)
    assert even_count == 25
    assert (50 - even_count) == 25
    for decade in range(10):
        in_decade = [n for n in numbers if decade * 10 <= n <= decade * 10 + 9]
        assert len(in_decade) == 5


def test_health() -> None:
    app = create_app(skip_model_load=True)
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["modelsLoaded"] is False


def test_models_returns_rank1_rank2_rank3() -> None:
    app = create_app(skip_model_load=True)
    app.state.registry = build_fake_registry()
    client = TestClient(app)
    response = client.get("/v1/models")
    assert response.status_code == 200
    models = response.json()["models"]
    assert [m["rank"] for m in models] == [1, 2, 3]
    assert [m["name"] for m in models] == [
        "fusion_advanced_rank1.pkl",
        "fusion_advanced_rank2.pkl",
        "fusion_advanced_rank3.pkl",
    ]


def test_predictive_is_deterministic_for_same_seed() -> None:
    app = create_app(skip_model_load=True)
    app.state.registry = build_fake_registry()
    client = TestClient(app)

    payload = {"seed": 1234, "mode": "predictive", "numbersPerGame": 50}
    response1 = client.post("/v1/predict", json=payload)
    response2 = client.post("/v1/predict", json=payload)

    assert response1.status_code == 200
    assert response2.status_code == 200
    body1 = response1.json()
    body2 = response2.json()
    assert body1["numbers"] == body2["numbers"]
    assert body1["source"] == "ensemble_rank123"
    assert body1["modelContrib"] == {"rank1": 0.5, "rank2": 0.3, "rank3": 0.2}
    assert_balanced(body1["numbers"])


def test_predict_rejects_numbers_per_game_different_from_50() -> None:
    app = create_app(skip_model_load=True)
    app.state.registry = build_fake_registry()
    client = TestClient(app)
    response = client.post(
        "/v1/predict",
        json={"seed": 1, "mode": "predictive", "numbersPerGame": 49},
    )
    assert response.status_code == 422
