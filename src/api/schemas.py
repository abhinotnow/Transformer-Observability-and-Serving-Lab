from pydantic import BaseModel, Field

from src.serving.runners import BackendName, LabelName


class HealthResponse(BaseModel):
    status: str
    loaded_backends: list[BackendName]
    context_size: int


class InspectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Input text to inspect.")
    backend: BackendName = Field(
        default="onnx_fp32",
        description="Serving runtime to execute.",
    )


class InspectResponse(BaseModel):
    backend: BackendName
    text: str
    tokens: list[str]
    seq_len: int
    logits: list[float]
    probabilities: list[float]
    predicted_label: LabelName
    attentions: list[list[list[list[float]]]]
    timings_ms: dict[str, float]


class BenchmarkRequest(BaseModel):
    seq_lengths: list[int] = Field(
        default=[16, 64, 256],
        min_length=1,
        max_length=5,
        description="Sequence lengths to sweep (each must be in 1..256).",
    )
    backends: list[BackendName] = Field(
        default=["pytorch", "onnx_fp32", "onnx_int8"],
        min_length=1,
        max_length=3,
    )
    warmup_runs: int = Field(default=3, ge=0, le=10)
    measure_runs: int = Field(default=10, ge=1, le=50)


class BenchmarkRowResponse(BaseModel):
    backend: BackendName
    seq_len: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    peak_mem_kb: float
    artifact_mb: float
    max_abs_diff: float


class BenchmarkResponse(BaseModel):
    warmup_runs: int
    measure_runs: int
    results: list[BenchmarkRowResponse]
