from ml_systems_lab.artifacts import load_run
from ml_systems_lab.benchmark import BenchmarkConfig, run_benchmark
from ml_systems_lab.training import TrainingConfig, train


def test_benchmark_reports_batch_and_process_memory(tmp_path) -> None:
    folder = tmp_path / "run"
    train(TrainingConfig(folder, epochs=2))
    results = run_benchmark(load_run(folder), BenchmarkConfig((1, 8), warmup=1, iterations=3))

    assert [row["batch_size"] for row in results] == [1, 8]
    assert all(row["throughput_samples_s"] > 0 for row in results)
    assert all(row["process_rss_mib"] > 0 for row in results)
