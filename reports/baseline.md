# Baseline run: digits MLP

Results from a real local CPU run on December 1, 2026. These are measurements from one environment, not targets guaranteed on another machine.

## Training and evaluation

```bash
ml-lab train --output-dir runs/digits-mlp --seed 42 --epochs 30
ml-lab evaluate --run-dir runs/digits-mlp
```

| Field | Result |
| --- | ---: |
| Training samples | 1,257 |
| Validation samples | 270 |
| Held-out test samples | 270 |
| Best epoch | 30 |
| Best validation loss | 0.092998 |
| Test accuracy | **97.78%** (264/270) |
| Test macro F1 | **0.9771** |

The confusion matrix shows six mistakes in total. Three were actual 8s predicted as 1s, one 8 was predicted as 2, one 1 as 4, and one 9 as 8. This breakdown is more useful than accuracy alone when deciding what to investigate next.

The test split was evaluated only after choosing the best epoch from validation loss. I did not tune the architecture on the held-out test results.

## CPU inference benchmark

```bash
ml-lab benchmark --run-dir runs/digits-mlp --batch-sizes 1 16 64 256 --warmup 30 --iterations 300
```

| Batch size | Median batch latency | p95 batch latency | Throughput (samples/s) |
| ---: | ---: | ---: | ---: |
| 1 | 0.020 ms | 0.020 ms | 49,240 |
| 16 | 0.033 ms | 0.052 ms | 455,661 |
| 64 | 0.043 ms | 0.062 ms | 1,379,344 |
| 256 | 0.082 ms | 0.130 ms | 2,829,892 |

These numbers come from a warm CPU process with one PyTorch CPU thread. The reported process RSS was about 284–286 MiB; most of that is the Python process and imported libraries, **not** just the network's weights. Batch throughput rises here, but per-batch latency also increases. Real service latency would include input parsing, request overhead, data transfer and other costs absent from this microbenchmark.

## Numerical verification

```bash
ml-lab numerics
```

- Stable custom loss remained finite for logits around +1000 and -1000.
- Naive `log(sum(exp(logits)))` was non-finite on the same inputs.
- Absolute loss difference versus `torch.nn.functional.cross_entropy`: **1.17e-15**.
- Maximum gradient difference versus central finite differences: **2.15e-11**.

## Environment

- Python 3.12
- PyTorch 2.5.1+cpu
- NumPy 2.3.5
- scikit-learn 1.8.0
- CPU-only execution; exact machine and virtualized CPU allocation may vary

The saved run metadata also contains the training history, full confusion matrix, preprocessing statistics and dependency versions. To regenerate the data, use the commands above in a clean environment.
