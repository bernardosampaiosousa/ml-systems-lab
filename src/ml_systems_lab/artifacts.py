"""Save model weights separately from human-readable run metadata."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .data import FEATURE_COUNT
from .model import build_model
from .provenance import file_sha256


@dataclass(frozen=True)
class LoadedRun:
    model: nn.Module
    metadata: dict[str, Any]
    mean: np.ndarray
    scale: np.ndarray


def save_run(folder: Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    weights_path = folder / "model.pt"
    metadata_path = folder / "metadata.json"
    if weights_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Run already exists in {folder}; choose a new output directory")

    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    metadata["weights_sha256"] = file_sha256(weights_path)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_run(folder: Path) -> LoadedRun:
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    mean = np.asarray(metadata["preprocessing"]["mean"], dtype=np.float32)
    scale = np.asarray(metadata["preprocessing"]["scale"], dtype=np.float32)
    if mean.shape != (FEATURE_COUNT,) or scale.shape != (FEATURE_COUNT,):
        raise ValueError("Saved preprocessing statistics do not match the model input")

    weights_path = folder / "model.pt"
    expected = metadata.get("weights_sha256")
    if expected is not None and file_sha256(weights_path) != expected:
        raise ValueError("Checkpoint checksum does not match metadata")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid saved preprocessing statistics")

    model = build_model()
    # Loading only a state_dict avoids deserializing arbitrary Python objects.
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return LoadedRun(model=model, metadata=metadata, mean=mean, scale=scale)
