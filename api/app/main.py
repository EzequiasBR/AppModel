from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import settings
from app.model_registry import ModelRegistry
from app.schemas import ModelsResponse, PredictRequest, PredictResponse


def _registry_from_state(request: Request) -> ModelRegistry:
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry unavailable.")
    return registry


def create_app(*, skip_model_load: bool = False) -> FastAPI:
    app = FastAPI(title=settings.app_name, version=settings.app_version)

    @app.exception_handler(ValidationError)
    async def validation_error_handler(_request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.on_event("startup")
    async def startup_event() -> None:
        if skip_model_load:
            return
        app.state.registry = ModelRegistry.from_artifacts(
            models_dir=settings.models_dir,
            leaderboard_path=settings.leaderboard_path,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        registry = getattr(app.state, "registry", None)
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "source": settings.source,
            "modelsLoaded": bool(registry),
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }

    @app.get("/v1/models", response_model=ModelsResponse)
    async def list_models(registry: ModelRegistry = Depends(_registry_from_state)) -> ModelsResponse:
        return ModelsResponse(models=registry.list_models())

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(
        payload: PredictRequest,
        registry: ModelRegistry = Depends(_registry_from_state),
    ) -> PredictResponse:
        try:
            prediction = registry.predict(
                seed=payload.seed,
                mode=payload.mode.value,
                numbers_per_game=payload.numbers_per_game,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return PredictResponse(
            **prediction,
            generatedAt=datetime.now(tz=timezone.utc).isoformat(),
        )

    return app


app = create_app()

