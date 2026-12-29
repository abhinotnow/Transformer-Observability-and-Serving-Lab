import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from scripts.benchmark import run_benchmark

from src.api.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    BenchmarkRowResponse,
    HealthResponse,
    InspectRequest,
    InspectResponse,
)
from src.model.config import ModelConfig
from src.serving.runners import BackendName, ModelRunner, create_runner

logger = logging.getLogger("transformer_serving_lab")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

BACKENDS: tuple[BackendName, ...] = ("pytorch", "onnx_fp32", "onnx_int8")
CONFIG = ModelConfig()
RUNNERS: dict[BackendName, ModelRunner] = {}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load all 3 serving backends once at startup (not per-request!)."""
    for backend in BACKENDS:
        RUNNERS[backend] = create_runner(backend=backend, config=CONFIG)
    yield
    RUNNERS.clear()


app = FastAPI(
    title="Transformer Observability & Serving Lab",
    description=(
        "White-box inspection and CPU serving benchmarks for chinna_BERT "
        "(~628k params, from-scratch PyTorch encoder trained on IMDB reviews)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next) -> Response:
    """Log method, path, status code, and total latency (ms) for every request."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "%s %s -> %s (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", loaded_backends=list(RUNNERS.keys()), context_size=CONFIG.context_size
    )


@app.post("/inspect", response_model=InspectResponse)
def inspect(req: InspectRequest) -> InspectResponse:
    runner = RUNNERS[req.backend]
    try:
        result = runner.inspect(req.text)
        return InspectResponse(**asdict(result))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/benchmark", response_model=BenchmarkResponse)
def benchmark(req: BenchmarkRequest) -> BenchmarkResponse:
    for seq_len in req.seq_lengths:
        if not (1 <= seq_len <= CONFIG.context_size):
            raise HTTPException(
                status_code=400,
                detail=f"seq_len {seq_len} out of range [1, {CONFIG.context_size}]",
            )

    rows = run_benchmark(
        seq_lengths=tuple(req.seq_lengths),
        backends=tuple(req.backends),
        warmup_runs=req.warmup_runs,
        measure_runs=req.measure_runs,
    )
    return BenchmarkResponse(
        warmup_runs=req.warmup_runs,
        measure_runs=req.measure_runs,
        results=[BenchmarkRowResponse(**asdict(r)) for r in rows],
    )
