import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from scripts.lab6.config import DEFAULT_CONFIG, PROJECT_ROOT, Lab6Config, load_config
from scripts.lab6.registry import ModelRegistry, RequestMetrics
from scripts.lab6.schemas import (
    PredictRequest,
    PredictResponse,
    VersionAction,
    VersionRegistration,
)


def create_app(
    config: Lab6Config | None = None, registry_path: Path | None = None
) -> FastAPI:
    settings = config or load_config()
    registry_file = registry_path or (
        PROJECT_ROOT / "reports" / "LAB6" / "registry.json"
    )
    registry = ModelRegistry(settings, registry_file)
    metrics = RequestMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = registry
        app.state.request_metrics = metrics
        yield

    app = FastAPI(
        title="Titanic variant 07 model service", version="1.0.0", lifespan=lifespan
    )
    app.state.registry = registry
    app.state.request_metrics = metrics

    @app.get("/health")
    def health():
        active = registry.acquire()
        return {
            "status": "ok",
            "active_version": active.version_id,
            "checkpoint_sha256": active.sha256,
        }

    @app.post("/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest):
        started = time.perf_counter()
        metrics.begin()
        succeeded = False
        try:
            version = registry.acquire()
            frame = pd.DataFrame([payload.model_dump()])
            features = version.preprocessor.transform(frame)
            # Keep this small CPU inference on the event-loop thread. In the
            # project's Windows/PyTorch build, Linear raised a native access
            # violation when FastAPI dispatched it to an AnyIO worker thread.
            with torch.inference_mode():
                logits = version.model(
                    torch.from_numpy(np.asarray(features, dtype=np.float32))
                )
                probability = float(torch.sigmoid(logits).item())
            succeeded = True
            return PredictResponse(
                probability_survived=probability,
                prediction=int(probability >= 0.5),
                version_id=version.version_id,
            )
        finally:
            metrics.finish(succeeded, (time.perf_counter() - started) * 1000)

    @app.get("/metrics")
    def get_metrics():
        return {
            "service": "titanic-inference",
            "active_version": registry.acquire().version_id,
            **metrics.snapshot(),
        }

    @app.get("/models")
    def get_models():
        return registry.list_versions()

    @app.post("/models", status_code=201)
    def register_model(payload: VersionRegistration):
        try:
            return registry.register(
                payload.version_id,
                payload.path,
                payload.sha256,
                payload.model_key,
                payload.metrics,
            )
        except (ValueError, FileNotFoundError, KeyError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/promote")
    def promote(payload: VersionAction):
        try:
            return registry.promote(payload.version_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404, detail=f"Версия {payload.version_id} не найдена"
            ) from error

    @app.post("/rollback")
    def rollback(payload: VersionAction):
        try:
            return registry.rollback(payload.version_id)
        except KeyError as error:
            raise HTTPException(
                status_code=404, detail=f"Версия {payload.version_id} не найдена"
            ) from error

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request, error):
        return JSONResponse(
            status_code=500, content={"detail": "Внутренняя ошибка сервиса"}
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    config = load_config(DEFAULT_CONFIG)
    uvicorn.run(
        "scripts.lab6.service:app",
        host=config.runtime.host,
        port=config.runtime.port,
        workers=1,
    )
