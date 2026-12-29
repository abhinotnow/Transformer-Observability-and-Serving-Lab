import csv
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from src.model.config import DEFAULT_WEIGHTS_PATH, ModelConfig
from src.serving.runners import BackendName, create_runner

SEQ_LENGTHS = (16, 32, 64, 128, 256)
BACKENDS: tuple[BackendName, ...] = ("pytorch", "onnx_fp32", "onnx_int8")
WARMUP_RUNS = 10
MEASURE_RUNS = 100
ARTIFACTS_DIR = Path("artifacts")
RESULTS_DIR = Path("artifacts/benchmarks")


@dataclass(frozen=True)
class BenchmarkRow:
    backend: BackendName
    seq_len: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    peak_mem_kb: float
    artifact_mb: float
    max_abs_diff: float


def artifact_size_mb(backend: BackendName) -> float:
    path_map: dict[BackendName, Path] = {
        "pytorch": DEFAULT_WEIGHTS_PATH,
        "onnx_fp32": ARTIFACTS_DIR / "chinna_bert_fp32.onnx",
        "onnx_int8": ARTIFACTS_DIR / "chinna_bert_int8.onnx",
    }
    return path_map[backend].stat().st_size / (1024 * 1024)


def run_benchmark(
    seq_lengths: tuple[int, ...] = SEQ_LENGTHS,
    backends: tuple[BackendName, ...] = BACKENDS,
    warmup_runs: int = WARMUP_RUNS,
    measure_runs: int = MEASURE_RUNS,
    batch_size: int = 1,
    seed: int = 42,
) -> list[BenchmarkRow]:
    config = ModelConfig()
    rng = np.random.default_rng(seed)
    runners = {backend: create_runner(backend=backend, config=config) for backend in backends}
    sizes = {backend: artifact_size_mb(backend) for backend in backends}
    rows: list[BenchmarkRow] = []

    for seq_len in seq_lengths:
        input_ids = rng.integers(1, config.vocab_size, size=(batch_size, seq_len), dtype=np.int64)
        attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)

        # Reference logits from PyTorch FP32 for numerical drift measurement.
        ref_runner = (
            runners["pytorch"] if "pytorch" in runners else create_runner("pytorch", config)
        )
        ref_logits = ref_runner.forward(input_ids, attention_mask)

        for backend in backends:
            runner = runners[backend]
            for _ in range(warmup_runs):
                runner.forward(input_ids, attention_mask)

            latencies_ms: list[float] = []
            tracemalloc.start()
            for _ in range(measure_runs):
                t0 = time.perf_counter()
                logits = runner.forward(input_ids, attention_mask)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            max_diff = float(np.max(np.abs(logits - ref_logits)))
            rows.append(
                BenchmarkRow(
                    backend=backend,
                    seq_len=seq_len,
                    p50_ms=float(np.percentile(latencies_ms, 50)),
                    p95_ms=float(np.percentile(latencies_ms, 95)),
                    mean_ms=float(np.mean(latencies_ms)),
                    peak_mem_kb=peak_bytes / 1024.0,
                    artifact_mb=sizes[backend],
                    max_abs_diff=max_diff,
                )
            )
    return rows


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    header = (
        "| Backend | Seq Len | p50 (ms) | p95 (ms) | Mean (ms) | "
        "Py Peak Alloc (KB) | Artifact (MB) | Max Abs Diff |"
    )
    divider = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, divider]
    for r in rows:
        lines.append(
            f"| `{r.backend}` | {r.seq_len} | {r.p50_ms:.3f} | {r.p95_ms:.3f} | "
            f"{r.mean_ms:.3f} | {r.peak_mem_kb:.1f} | {r.artifact_mb:.3f} | {r.max_abs_diff:.6f} |"
        )
    return "\n".join(lines)


def save_outputs(rows: list[BenchmarkRow], out_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "cpu_benchmark.csv"
    md_path = out_dir / "cpu_benchmark.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(BenchmarkRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    md_path.write_text(format_markdown_table(rows) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    print(f"Running CPU benchmark: warmup={WARMUP_RUNS}, measure={MEASURE_RUNS}, batch=1")
    rows = run_benchmark()
    table = format_markdown_table(rows)
    csv_path, md_path = save_outputs(rows)
    print("\n" + table)
    print(f"\nSaved:\n  {csv_path}\n  {md_path}")


if __name__ == "__main__":
    main()
