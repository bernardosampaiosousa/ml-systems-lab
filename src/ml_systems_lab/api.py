"""Serve one trained checkpoint without retraining on requests."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .artifacts import load_run
from .inference import predict
from .monitoring import InferenceSample, PredictionMetrics

Pixel = Annotated[float, Field(strict=True, ge=0, le=16, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    pixels: list[Pixel] = Field(min_length=64, max_length=64)
    top_k: int = Field(default=3, ge=1, le=10, strict=True)


def create_app(run_dir: Path | None = None) -> FastAPI:
    folder = run_dir or Path(os.environ.get("ML_RUN_DIR", "runs/digits-mlp"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(1)
        app.state.run = load_run(folder)
        app.state.metrics = PredictionMetrics()
        yield

    app = FastAPI(title="ML Systems Lab", version="0.2.0", lifespan=lifespan)
    assets = Path(__file__).resolve().parent / "web"
    app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.middleware("http")
    async def observe_prediction(request: Request, call_next):
        if request.method != "POST" or request.url.path != "/predict":
            return await call_next(request)
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            app.state.metrics.record(
                status,
                (perf_counter() - started) * 1000,
                getattr(request.state, "inference_sample", None),
            )

    @app.get("/metrics")
    def metrics():
        return {
            "checkpoint_sha256": app.state.run.metadata.get("weights_sha256"),
            **app.state.metrics.snapshot(),
        }

    @app.get("/", include_in_schema=False)
    def demo():
        return FileResponse(
            assets / "index.html",
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def classify(payload: PredictionRequest, request: Request):
        # Use exactly the scaler and weights saved by the training pipeline.
        started = perf_counter()
        values = np.asarray(payload.pixels, dtype=np.float32)
        result = predict(app.state.run, values, payload.top_k)
        request.state.inference_sample = InferenceSample(
            (perf_counter() - started) * 1000,
            result["predicted_digit"],
            result["confidence"],
        )
        return result

    return app
