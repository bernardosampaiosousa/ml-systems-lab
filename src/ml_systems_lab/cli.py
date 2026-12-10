"""Small CLI so training and inference can be reproduced from a terminal."""

import argparse
import json
from pathlib import Path

from .artifacts import load_run
from .benchmark import BenchmarkConfig, run_benchmark
from .comparison import compare_models, write_comparison
from .inference import example_features, predict, read_feature_file
from .numerics import check_numerics
from .training import TrainingConfig, evaluate_saved_run, train


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-lab", description="Train and inspect a digits classifier"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    training = sub.add_parser("train", help="Train a model and save the best checkpoint")
    training.add_argument("--output-dir", type=Path, default=Path("runs/digits-mlp"))
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--patience", type=int, default=6)

    evaluation = sub.add_parser("evaluate", help="Evaluate the saved model on held-out test data")
    evaluation.add_argument("--run-dir", type=Path, default=Path("runs/digits-mlp"))

    inference = sub.add_parser("infer", help="Classify one raw 8x8 digit")
    inference.add_argument("--run-dir", type=Path, default=Path("runs/digits-mlp"))
    values = inference.add_mutually_exclusive_group(required=True)
    values.add_argument("--sample-index", type=int, help="Index from scikit-learn's digits dataset")
    values.add_argument("--features-file", type=Path, help="JSON file with 64 pixel values")
    inference.add_argument("--top-k", type=int, default=3)

    bench = sub.add_parser("benchmark", help="Measure CPU inference latency and throughput")
    bench.add_argument("--run-dir", type=Path, default=Path("runs/digits-mlp"))
    bench.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64, 256])
    bench.add_argument("--warmup", type=int, default=10)
    bench.add_argument("--iterations", type=int, default=100)

    comparison = sub.add_parser("compare", help="Compare four fixed classifiers on CPU")
    comparison.add_argument("--seed", type=int, default=42)
    comparison.add_argument("--epochs", type=int, default=30)
    comparison.add_argument("--iterations", type=int, default=100)
    comparison.add_argument("--output", type=Path, default=Path("runs/comparison.json"))

    sub.add_parser("numerics", help="Stress-test cross-entropy and check gradients")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)

    try:
        if args.command == "train":
            metadata = train(
                TrainingConfig(
                    output_dir=args.output_dir,
                    seed=args.seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    patience=args.patience,
                )
            )
            print(f"Checkpoint: {args.output_dir / 'model.pt'}")
            print(f"Best epoch: {metadata['best_epoch']}")
            print(f"Validation loss: {metadata['best_validation_loss']:.4f}")
            print(f"Test accuracy: {metadata['test_metrics']['accuracy']:.2%}")
            print(f"Test macro F1: {metadata['test_metrics']['macro_f1']:.4f}")

        elif args.command == "evaluate":
            print(json.dumps(evaluate_saved_run(args.run_dir), indent=2))

        elif args.command == "infer":
            actual = None
            if args.sample_index is not None:
                raw, actual = example_features(args.sample_index)
            else:
                raw = read_feature_file(args.features_file)
            result = predict(load_run(args.run_dir), raw, args.top_k)
            if actual is not None:
                result["actual_digit"] = actual
            print(json.dumps(result, indent=2))

        elif args.command == "benchmark":
            results = run_benchmark(
                load_run(args.run_dir),
                BenchmarkConfig(tuple(args.batch_sizes), args.warmup, args.iterations),
            )
            print("batch  median ms    p95 ms   samples/s   RSS MiB")
            for item in results:
                print(
                    f"{item['batch_size']:>5}  {item['median_ms']:>9.3f}  "
                    f"{item['p95_ms']:>8.3f}  {item['throughput_samples_s']:>10.0f}  "
                    f"{item['process_rss_mib']:>8.1f}"
                )
        elif args.command == "compare":
            if args.output.exists():
                raise FileExistsError(f"Report already exists: {args.output}")
            report = compare_models(args.seed, args.epochs, args.iterations)
            write_comparison(args.output, report)
            print("model                 accuracy  macro F1  p95 ms (batch 1)")
            for row in report["models"]:
                print(
                    f"{row['model']:<22} {row['accuracy']:>8.2%}  "
                    f"{row['macro_f1']:>8.4f}  {row['inference'][0]['p95_ms']:>16.3f}"
                )
            print(f"Report: {args.output}")

        elif args.command == "numerics":
            print(json.dumps(check_numerics(), indent=2))
        return 0
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        # Keep expected user errors short; a traceback isn't useful for a typo.
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
