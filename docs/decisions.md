# Decisions behind the pipeline

This document covers the tradeoffs that are easy to miss when only reading the training loop.

## Why a train/validation/test split?

Validation data is used to choose the checkpoint, so it's part of the development process. The test set stays untouched until that choice is final. Reusing the test set after every small change makes its final score less meaningful.

The split happens **before** scaling. I used scikit-learn's `StandardScaler` because this is a small tabular dataset; writing custom normalization math would add code without improving the result. The saved mean and scale become part of the model artifact.

## Why `state_dict` instead of saving the entire model?

The model architecture is only a few layers and is already in source control. Saving weights separately keeps the checkpoint smaller and avoids tying it to a pickled Python class. Loading uses `weights_only=True`; metadata stays in JSON so it can be read without Python.

## Why early stopping on validation loss?

It's easy to keep training until accuracy looks good on the test set. That's a subtle form of tuning on the test set, so the pipeline stops according to validation loss and evaluates the held-out set only at the end. The best weights are copied in memory, then written once after training.

## Why not use a notebook?

Notebooks are excellent for exploring data. I chose a CLI because the same steps should work in a clean environment and in CI without remembering which cells to run. A fixed command and seed also make failed runs easier to reproduce.

## What exactly does the benchmark time?

It times the Python call that runs one inference batch, including dispatch overhead. Warmup calls happen before the timer. I report median and p95 instead of only an average because latency distributions often have outliers.

The RSS memory figure is the whole process at measurement time. It is useful context, but I would not call it peak model memory. For GPU work I would use CUDA events and CUDA memory counters instead of reusing this CPU benchmark unchanged.

## Why implement cross-entropy again in the numerical check?

I wouldn't replace PyTorch's loss function in the training loop. It is already optimized and extensively tested. But implementing a stable log-sum-exp separately makes it easy to demonstrate *why* subtracting the largest logit matters: a direct exponential on a logit near 1000 overflows.

The gradient check compares autograd against central finite differences. The two methods are independent enough that agreement is reassuring, though a tiny difference alone is not a mathematical proof that the implementation is correct. I use float64 here to reduce rounding error in the numerical estimate.
