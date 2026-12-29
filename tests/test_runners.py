from pathlib import Path

import numpy as np
import pytest
from src.model.config import DEFAULT_TOKENIZER_PATH, DEFAULT_WEIGHTS_PATH, ModelConfig
from src.serving.runners import (
    BackendName,
    InspectResult,
    create_runner,
)

ARTIFACTS_DIR = Path("artifacts")


@pytest.fixture(scope="module")
def config() -> ModelConfig:
    return ModelConfig()


@pytest.mark.parametrize("backend", ["pytorch", "onnx_fp32", "onnx_int8"])
def test_inspect_contract_and_timings(config: ModelConfig, backend: BackendName) -> None:
    runner = create_runner(
        backend=backend,
        config=config,
        weights_path=DEFAULT_WEIGHTS_PATH,
        tokenizer_path=DEFAULT_TOKENIZER_PATH,
        artifacts_dir=ARTIFACTS_DIR,
    )
    result = runner.inspect("This movie was genuinely wonderful and moving.")

    assert isinstance(result, InspectResult)
    assert result.backend == backend
    assert len(result.tokens) == result.seq_len
    assert result.seq_len > 0

    assert len(result.logits) == config.num_classes
    assert len(result.probabilities) == config.num_classes
    assert abs(sum(result.probabilities) - 1.0) < 1e-4
    assert result.predicted_label in {"negative", "positive"}

    attn = np.array(result.attentions)
    assert attn.shape == (config.n_blocks, config.n_heads, result.seq_len, result.seq_len)
    assert np.isfinite(attn).all()
    np.testing.assert_allclose(attn.sum(axis=-1), np.ones_like(attn.sum(axis=-1)), atol=1e-4)

    for key in ("tokenize_ms", "forward_ms", "postprocess_ms", "total_ms"):
        assert key in result.timings_ms
        assert result.timings_ms[key] >= 0.0


@pytest.mark.parametrize("backend", ["pytorch", "onnx_fp32", "onnx_int8"])
def test_forward_only_returns_logits(config: ModelConfig, backend: BackendName) -> None:
    runner = create_runner(
        backend=backend,
        config=config,
        weights_path=DEFAULT_WEIGHTS_PATH,
        tokenizer_path=DEFAULT_TOKENIZER_PATH,
        artifacts_dir=ARTIFACTS_DIR,
    )
    input_ids = np.ones((1, 16), dtype=np.int64)
    attention_mask = np.ones((1, 16), dtype=np.int64)

    logits = runner.forward(input_ids, attention_mask)
    assert logits.shape == (1, config.num_classes)
    assert np.isfinite(logits).all()


def test_unknown_backend_raises_value_error(config: ModelConfig) -> None:
    with pytest.raises(ValueError):
        create_runner(
            backend="unknown_engine",  # type: ignore[arg-type]
            config=config,
        )
