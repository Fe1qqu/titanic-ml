"""FastAPI wrapper that adds bounded parallel batch inference to Lab 6."""

import logging
import math
import os
import threading
import time
from typing import Annotated

import numpy as np
import torch
from fastapi import Body, FastAPI, Query
from joblib import Parallel, delayed

from scripts.lab6.schemas import PredictRequest, PredictResponse
from scripts.lab6.service import app as lab6_app
from scripts.lab7.config import DEFAULT_CONFIG, Lab7Config, load_config
from scripts.lab7.inference import transform_chunk

LOG = logging.getLogger("lab7.service")


def run_parallel_predictions(
    rows,
    active,
    workers: int,
    parallel_factory=Parallel,
    transform_function=transform_chunk,
):
    chunk_size = math.ceil(len(rows) / workers)
    chunks = [
        rows[index : index + chunk_size] for index in range(0, len(rows), chunk_size)
    ]
    try:
        executor = (
            parallel_factory
            if isinstance(parallel_factory, Parallel)
            else parallel_factory(n_jobs=workers, backend="threading")
        )
        outputs = executor(
            delayed(transform_function)(chunk, active.preprocessor) for chunk in chunks
        )
    except Exception as error:
        # A failed worker pool must not take down the API process.
        LOG.exception("Parallel inference failed; retrying sequentially")
        outputs = [transform_function(rows, active.preprocessor)]
        LOG.warning("Sequential fallback used after: %s", type(error).__name__)
    features = np.concatenate(outputs, axis=0)
    with torch.inference_mode():
        logits = active.model(torch.from_numpy(features))
        probabilities = torch.sigmoid(logits).reshape(-1).cpu().numpy()
    return [
        {
            "probability_survived": float(probability),
            "prediction": int(probability >= 0.5),
            "version_id": active.version_id,
        }
        for probability in probabilities
    ]


def create_app(config: Lab7Config | None = None) -> FastAPI:
    settings = config or load_config()
    app = lab6_app
    available_workers = min(settings.runtime.max_workers, os.cpu_count() or 1)
    app.state.lab7_config = settings
    app.state.parallel_pools = {}
    app.state.parallel_pool_lock = threading.Lock()

    @app.post("/predict/batch")
    async def predict_batch(
        payload: Annotated[
            list[PredictRequest],
            Body(min_length=1, max_length=settings.runtime.batch_limit),
        ],
        workers: Annotated[int, Query(ge=1, le=available_workers)] = 1,
    ):
        rows = [item.model_dump() for item in payload]
        started = time.perf_counter()
        request_metrics = app.state.request_metrics
        request_metrics.begin()
        succeeded = False
        try:
            active = app.state.registry.acquire()
            with app.state.parallel_pool_lock:
                executor = app.state.parallel_pools.get(workers)
                if executor is None:
                    executor = Parallel(n_jobs=workers, backend="threading")
                    app.state.parallel_pools[workers] = executor
            outputs = run_parallel_predictions(
                rows, active, workers, parallel_factory=executor
            )
            succeeded = True
            return [PredictResponse.model_validate(item) for item in outputs]
        finally:
            request_metrics.finish(succeeded, (time.perf_counter() - started) * 1000)

    app.title = "Titanic variant 07 parallel model service"
    app.version = "1.1.0"
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    config = load_config(DEFAULT_CONFIG)
    uvicorn.run(
        "scripts.lab7.service:app",
        host=config.runtime.host,
        port=config.runtime.port,
        workers=1,
    )
