"""Serve one trained checkpoint without retraining on requests."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .artifacts import load_run
from .inference import predict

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
        yield

    app = FastAPI(title="ML Systems Lab", version="0.2.0", lifespan=lifespan)
    assets = Path(__file__).resolve().parent / "web"
    app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/", include_in_schema=False)
    def demo():
        return FileResponse(
            assets / "index.html",
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; object-src 'none'; "
                    "frame-ancestors 'none'; base-uri 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def classify(request: PredictionRequest):
        # Use exactly the scaler and weights saved by the training pipeline.
        values = np.asarray(request.pixels, dtype=np.float32)
        return predict(app.state.run, values, request.top_k)

    return app
