from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from src.model.config import DEFAULT_WEIGHTS_PATH, ModelConfig
from src.model.transformer import ChinnaBERT

ARTIFACTS_DIR = Path("artifacts")
FP32_SERVING_PATH = ARTIFACTS_DIR / "chinna_bert_fp32.onnx"
INT8_SERVING_PATH = ARTIFACTS_DIR / "chinna_bert_int8.onnx"
FP32_INSPECT_PATH = ARTIFACTS_DIR / "chinna_bert_inspect_fp32.onnx"
INT8_INSPECT_PATH = ARTIFACTS_DIR / "chinna_bert_inspect_int8.onnx"


@pytest.fixture(scope="module")
def config() -> ModelConfig:
    return ModelConfig()


@pytest.fixture(scope="module")
def pt_model(config: ModelConfig) -> ChinnaBERT:
    model = ChinnaBERT(
        vocab_size=config.vocab_size,
        context_size=config.context_size,
        n_embd=config.n_embd,
        n_heads=config.n_heads,
        n_blocks=config.n_blocks,
        dropout=config.dropout,
    )
    state_dict = torch.load(DEFAULT_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@pytest.mark.parametrize(
    "onnx_path",
    [FP32_SERVING_PATH, INT8_SERVING_PATH, FP32_INSPECT_PATH, INT8_INSPECT_PATH],
)
def test_onnx_artifacts_exist_and_are_valid(onnx_path: Path) -> None:
    assert onnx_path.exists(), f"Missing {onnx_path}. Run `uv run python scripts/export_onnx.py`."
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)


@pytest.mark.parametrize(("batch_size", "seq_len"), [(1, 16), (2, 64), (1, 256)])
@torch.no_grad()
def test_serving_fp32_matches_pytorch(
    pt_model: ChinnaBERT, config: ModelConfig, batch_size: int, seq_len: int
) -> None:
    input_ids = torch.randint(1, config.vocab_size, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    pt_logits = pt_model(input_ids, attention_mask).numpy()

    session = ort.InferenceSession(str(FP32_SERVING_PATH), providers=["CPUExecutionProvider"])
    (ort_logits,) = session.run(
        None,
        {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()},
    )

    assert ort_logits.shape == pt_logits.shape
    np.testing.assert_allclose(ort_logits, pt_logits, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_inspect_fp32_matches_pytorch_with_attentions(
    pt_model: ChinnaBERT, config: ModelConfig
) -> None:
    input_ids = torch.tensor([[12, 45, 78, 9, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)

    pt_logits, pt_attn = pt_model(input_ids, attention_mask, return_attention=True)

    session = ort.InferenceSession(str(FP32_INSPECT_PATH), providers=["CPUExecutionProvider"])
    ort_logits, ort_attn = session.run(
        None,
        {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()},
    )

    assert ort_logits.shape == (1, config.num_classes)
    assert ort_attn.shape == (1, config.n_blocks, config.n_heads, 6, 6)
    np.testing.assert_allclose(ort_logits, pt_logits.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(ort_attn, pt_attn.numpy(), atol=1e-4, rtol=1e-4)
    expected_sums = np.ones((1, config.n_blocks, config.n_heads, 6))
    np.testing.assert_allclose(ort_attn.sum(axis=-1), expected_sums, atol=1e-4)


@torch.no_grad()
def test_int8_artifacts_run_and_stay_finite(pt_model: ChinnaBERT, config: ModelConfig) -> None:
    input_ids = torch.tensor([[12, 45, 78, 9, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
    pt_logits = pt_model(input_ids, attention_mask).numpy()

    serving_sess = ort.InferenceSession(str(INT8_SERVING_PATH), providers=["CPUExecutionProvider"])
    (int8_logits,) = serving_sess.run(
        None,
        {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()},
    )
    assert np.isfinite(int8_logits).all()

    max_diff = float(np.max(np.abs(int8_logits - pt_logits)))
    print(f"\n[INT8 serving drift] max |int8 - fp32| = {max_diff:.6f}")

    inspect_sess = ort.InferenceSession(str(INT8_INSPECT_PATH), providers=["CPUExecutionProvider"])
    insp_logits, insp_attn = inspect_sess.run(
        None,
        {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()},
    )
    assert insp_logits.shape == (1, config.num_classes)
    assert insp_attn.shape == (1, config.n_blocks, config.n_heads, 6, 6)
    assert np.isfinite(insp_logits).all()
    assert np.isfinite(insp_attn).all()
