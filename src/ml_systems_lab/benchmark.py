"""Measure end-to-end batch inference on CPU, not a synthetic matrix multiply."""

import statistics
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import psutil
import torch

from .artifacts import LoadedRun
from .data import load_raw_digits, scale_input
from .model import logits_for


@dataclass(frozen=True)
class BenchmarkConfig:
    batch_sizes: tuple[int, ...] = (1, 16, 64, 256)
    warmup: int = 10
    iterations: int = 100

    def validate(self) -> None:
        if not self.batch_sizes or any(value <= 0 for value in self.batch_sizes):
            raise ValueError("batch_sizes must contain positive integers")
        if self.warmup < 0 or self.iterations < 2:
            raise ValueError("warmup must be >= 0 and iterations must be >= 2")


def run_benchmark(run: LoadedRun, config: BenchmarkConfig) -> list[dict[str, float | int]]:
    config.validate()
    raw, _ = load_raw_digits()
    process = psutil.Process()
    results = []

    for batch_size in config.batch_sizes:
        # Use actual normalized digit features. We repeat samples only to reach
        # the requested batch size, not to inflate the reported throughput.
        chosen = raw[np.arange(batch_size) % len(raw)]
        batch = torch.from_numpy(scale_input(chosen, run.mean, run.scale))

        for _ in range(config.warmup):
            logits_for(run.model, batch)

        timings = []
        for _ in range(config.iterations):
            started = perf_counter()
            logits_for(run.model, batch)
            timings.append((perf_counter() - started) * 1000)

        samples_per_second = batch_size * config.iterations / (sum(timings) / 1000)
        results.append(
            {
                "batch_size": batch_size,
                "median_ms": statistics.median(timings),
                "p95_ms": float(np.percentile(timings, 95)),
                "throughput_samples_s": samples_per_second,
                # RSS is the whole process, including Python/PyTorch libraries. It
                # is useful for comparing runs, not a measurement of model size.
                "process_rss_mib": process.memory_info().rss / 1024**2,
            }
        )

    return results
