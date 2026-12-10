# ML Systems Lab

A small machine-learning system that does more than fit a model in a notebook. It trains a PyTorch classifier, chooses a checkpoint using validation data, saves everything needed for inference, and measures how batching changes CPU latency and throughput.

The dataset is the [8x8 handwritten digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) included with scikit-learn. It's lightweight enough to run on an ordinary laptop, which makes it useful for testing the engineering around a model without waiting on a GPU.

## What is in the project

- **Training:** deterministic random seed, stratified train/validation/test splits, early stopping and best-checkpoint selection.
- **Inference:** loads only model weights and preprocessing statistics; accepts a dataset sample or a JSON array of 64 pixel values.
- **Evaluation:** accuracy, macro F1 and a confusion matrix on a held-out test set.
- **Benchmarking:** warmup runs, median and p95 batch latency, throughput and process memory (RSS).
- **Numerical checks:** a stable cross-entropy implementation, extreme-logit stress test and finite-difference gradient comparison.
- **Tests:** split isolation, preprocessing checks, checkpoint round-trip, reproducibility, input validation, benchmark output and numerical stability.

This is a CPU-first project, not a claim that a toy digit classifier is production-ready. The main point is making each step inspectable and repeatable.

For a real run with seed 42, the test accuracy was **97.78%** and the macro F1 was **0.9771**. The training setup, measured batch timings and numerical checks are recorded in [the baseline report](reports/baseline.md).

## Model comparison

Run a fixed four-model experiment on the CPU:

```bash
ml-lab compare --seed 42 --epochs 30 --iterations 100 --output runs/comparison.json
```

The comparison includes logistic regression, a 100-tree random forest, an RBF SVM and the existing PyTorch MLP. All use the same stratified train/validation/test split and training-only scaling. The three classical models use fixed settings and the training partition only; the MLP also uses validation data for checkpoint selection. Test scores are descriptive, not used to tune the experiment.

The JSON report includes accuracy, macro precision, recall and F1, fit-pipeline duration, warmed-up median/p95 latency and throughput for batches of 1 and 64, and environment versions. Timings use one CPU thread for the controlled numerical libraries and preprocessed inputs. The MLP fit-pipeline time includes validation, checkpoint writing and initial evaluation; it is not directly equivalent to estimator.fit time. Inference includes class prediction but not HTTP or preprocessing. No process-RSS comparison is claimed because the models run in one process.

GitHub Actions runs the experiment and uploads the measured JSON artifact. The report is never overwritten automatically. These are small-dataset CPU measurements, not production capacity or evidence of general model superiority.

## Quick start

Requires Python 3.10 or newer. In a new virtual environment, install the CPU build of PyTorch and then the project:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,serve]"
```

Train and save a run:

```bash
ml-lab train --output-dir runs/digits-mlp --seed 42 --epochs 30
```

The command prints the best epoch, validation loss and held-out test metrics. It also writes two files:

```text
runs/digits-mlp/
  model.pt       # weights only
  metadata.json  # scaler, seed, hyperparameters and metrics
```

Inspect the saved run without retraining:

```bash
ml-lab evaluate --run-dir runs/digits-mlp
ml-lab infer --run-dir runs/digits-mlp --sample-index 12
ml-lab benchmark --run-dir runs/digits-mlp --batch-sizes 1 16 64 256
ml-lab numerics
```

For a custom input, make a JSON file containing 64 numbers in row-major order, representing an 8x8 grayscale image on the dataset's 0-16 scale:

```bash
ml-lab infer --run-dir runs/digits-mlp --features-file my_digit.json --top-k 3
```

The source dataset is packaged with scikit-learn, so no API key, dataset download or cloud account is needed.

## Serve a trained model

After training a checkpoint as above, install the optional HTTP service:

```bash
python -m pip install -e ".[serve]"
ML_RUN_DIR=runs/digits-mlp uvicorn ml_systems_lab.api:create_app --factory
```

On PowerShell, set `$env:ML_RUN_DIR = "runs/digits-mlp"` before running uvicorn. Open http://localhost:8000 for an interactive 8x8 drawing grid, or http://localhost:8000/docs for the API reference. The service loads the checkpoint once at startup and never trains on a request.

`POST /predict` accepts a JSON object containing `pixels` (64 numbers between 0 and 16) and optional `top_k` (1–10). The response contains the predicted digit and ranked model probabilities. The probabilities are not calibrated confidence guarantees. Hand-drawn inputs can differ from the dataset, so the baseline test accuracy does not describe drawing-grid accuracy.

To build a self-contained local demo:

```bash
docker build -t ml-systems-lab .
docker run --rm -p 127.0.0.1:8000:8000 ml-systems-lab
```

The image trains a fresh checkpoint during build using seed 42; measured metrics can vary with dependency versions. This is a local demonstration, without authentication or production request limits. For tests install `.[dev,serve]`.

## Reproducibility and data leakage

The split is stratified and fixed by `--seed`. The `StandardScaler` is **fitted on the training split only**. Validation and test samples use those exact statistics; otherwise the preprocessing step would leak information about the held-out data.

Training uses a fixed PyTorch `DataLoader` shuffle generator and deterministic CPU operations. We select the model on validation loss, then calculate test metrics **once, after model selection**. This prevents the test set from becoming an informal tuning signal.

The saved `metadata.json` records the seed, model settings, data-split sizes, training history, preprocessing statistics and library versions. Inference reads those saved statistics rather than fitting a new scaler.

Two independent CPU runs with the same seed and dependency versions should produce the same training history. Results can differ on other hardware or newer library versions; this project does not promise bitwise reproducibility on every accelerator.

## Performance measurements

The benchmark uses the same normalized digit features as inference. It warms up the model before collecting timings, then measures each batch with `time.perf_counter()`.

| Metric | Meaning |
| --- | --- |
| Median latency | Typical time to process an entire batch |
| p95 latency | Upper-end batch latency in the measured sample |
| Samples/second | End-to-end batch throughput |
| Process RSS | Resident memory of the whole Python process, including libraries |

RSS is **not** the model's standalone memory footprint or a reliable peak-memory measurement. The benchmark runs on CPU; GPU timings would require explicit synchronization and a different memory metric. Avoid comparing raw numbers from different machines.

Try a few batch sizes and inspect the tradeoff: a large batch should improve throughput in many environments, while a single request can have lower individual latency. The point is to measure rather than assume.

## Numerical stability check

Run `ml-lab numerics` to compare a hand-written log-sum-exp cross-entropy against PyTorch's built-in loss. The check uses logits around +1000 and -1000: directly exponentiating those numbers produces non-finite results, whereas subtracting the row maximum before `exp` keeps the calculation stable. It also compares autograd with a central finite-difference gradient estimate.

We do **not** use the hand-written loss for model training. PyTorch already provides a tested, optimized implementation; the extra code exists to isolate and verify a common numerical failure mode. See `src/ml_systems_lab/numerics.py`.

## Tests and lint

```bash
python -m pytest
ruff check .
ruff format --check .
```

The GitHub Actions workflow installs the CPU-only PyTorch wheel, runs the tests and checks formatting/lint rules on pull requests.

## Project layout

```text
src/ml_systems_lab/
  data.py          split, scaling and input validation
  model.py         neural network definition
  training.py      training loop and evaluation metrics
  artifacts.py     save/load weights and metadata
  inference.py     per-sample predictions
  benchmark.py     CPU latency, throughput and memory
  numerics.py      log-sum-exp stability and gradient verification
  cli.py           train/evaluate/infer/benchmark/numerics commands
tests/             correctness and reproducibility checks
docs/decisions.md  technical choices and tradeoffs
reports/baseline.md measured results from one CPU run
```

The implementation is intentionally straightforward. No configuration framework, experiment server or distributed trainer is necessary for this dataset. Those additions would make the demo harder to understand without solving a real problem here.

## Next experiments

- Compare the MLP with a linear classifier and see whether the extra capacity helps.
- Measure how model size, batch size and CPU thread count affect throughput.
- Export the network for an alternate inference runtime and compare numerical differences.

These are ideas for later experiments, not results claimed by this version.
