"""Train once, choose a checkpoint on validation data, then test it."""

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .artifacts import LoadedRun, load_run, save_run
from .data import DigitSplits, load_digit_splits, load_raw_digits, scale_input
from .model import build_model, logits_for
from .provenance import data_provenance, experiment_environment, saved_test_indices


@dataclass(frozen=True)
class TrainingConfig:
    output_dir: Path
    seed: int = 42
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 0.001
    patience: int = 6

    def validate(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            raise ValueError("epochs, batch_size and patience must all be positive")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be between 0 and 1")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    # This dataset is tiny. One CPU thread removes thread scheduling noise
    # and is usually faster than spinning up a large BLAS thread pool.
    torch.set_num_threads(1)


def _as_tensors(x: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def _validation_loss(model: nn.Module, split: DigitSplits, criterion: nn.Module) -> float:
    scores = logits_for(model, torch.from_numpy(split.val_x))
    targets = torch.from_numpy(split.val_y)
    return float(criterion(scores, targets).item())


def classification_metrics(scores: torch.Tensor, targets: np.ndarray) -> dict[str, Any]:
    predicted = scores.argmax(dim=1).numpy()
    return {
        "accuracy": float(accuracy_score(targets, predicted)),
        "macro_f1": float(f1_score(targets, predicted, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predicted, labels=list(range(10))).tolist(),
    }


def train(config: TrainingConfig) -> dict[str, Any]:
    config.validate()
    seed_everything(config.seed)
    split = load_digit_splits(config.seed)
    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.0001)

    # A separate generator fixes the shuffle order independently of model initialization.
    train_loader = DataLoader(
        _as_tensors(split.train_x, split.train_y),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
        num_workers=0,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_weights = None
    stale_epochs = 0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)

        val_loss = _validation_loss(model, split, criterion)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / len(split.train_y),
                "val_loss": val_loss,
            }
        )
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    assert best_weights is not None
    # We select the model without looking at the held-out test set.
    model.load_state_dict(best_weights)
    test_scores = logits_for(model, torch.from_numpy(split.test_x))
    test_metrics = classification_metrics(test_scores, split.test_y)

    metadata: dict[str, Any] = {
        "dataset": "scikit-learn digits (8x8 handwritten images)",
        "seed": config.seed,
        "train_size": len(split.train_y),
        "val_size": len(split.val_y),
        "test_size": len(split.test_y),
        "hyperparameters": {
            "max_epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "patience": config.patience,
        },
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "test_metrics": test_metrics,
        "history": history,
        "preprocessing": {
            "mean": split.mean.tolist(),
            "scale": split.scale.tolist(),
        },
        "data_provenance": data_provenance(split),
        "environment": experiment_environment(),
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    save_run(config.output_dir, model, metadata)
    return metadata


def evaluate_saved_run(folder: Path) -> dict[str, Any]:
    loaded: LoadedRun = load_run(folder)
    raw, labels = load_raw_digits()
    if "data_provenance" in loaded.metadata:
        test_ids = saved_test_indices(loaded.metadata, raw, labels)
    else:
        # Older checkpoints recorded only a seed; keep their original evaluation path.
        test_ids = load_digit_splits(int(loaded.metadata["seed"])).test_ids
    test_x = scale_input(raw[test_ids], loaded.mean, loaded.scale)
    scores = logits_for(loaded.model, torch.from_numpy(test_x))
    return classification_metrics(scores, labels[test_ids])
