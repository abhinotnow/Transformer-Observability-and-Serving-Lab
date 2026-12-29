from pathlib import Path

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from src.model.config import DEFAULT_WEIGHTS_PATH, ModelConfig
from src.model.transformer import ChinnaBERT

ARTIFACTS_DIR = Path("artifacts")
FP32_SERVING_PATH = ARTIFACTS_DIR / "chinna_bert_fp32.onnx"
INT8_SERVING_PATH = ARTIFACTS_DIR / "chinna_bert_int8.onnx"
FP32_INSPECT_PATH = ARTIFACTS_DIR / "chinna_bert_inspect_fp32.onnx"
INT8_INSPECT_PATH = ARTIFACTS_DIR / "chinna_bert_inspect_int8.onnx"

device = "cpu"


class ServingWrapper(nn.Module):
    """Exposes logits only for the hot serving / benchmark ONNX graph."""

    def __init__(self, model: ChinnaBERT) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, attention_mask, return_attention=False)


class InspectWrapper(nn.Module):
    """Exposes (logits, attentions) for the observability ONNX graph."""

    def __init__(self, model: ChinnaBERT) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, attention_mask, return_attention=True)


def load_model(config: ModelConfig, weights_path: Path = DEFAULT_WEIGHTS_PATH) -> ChinnaBERT:
    model = ChinnaBERT(
        vocab_size=config.vocab_size,
        context_size=config.context_size,
        n_embd=config.n_embd,
        n_heads=config.n_heads,
        n_blocks=config.n_blocks,
        dropout=config.dropout,
    ).to(device)

    state_dict = torch.load(
        weights_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_fp32(
    wrapper: nn.Module,
    output_path: Path,
    config: ModelConfig,
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    dummy_ids = torch.randint(1, config.vocab_size, (1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)

    torch.onnx.export(
        model=wrapper,
        args=(dummy_ids, dummy_mask),
        f=str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )


def quantize_to_int8(fp32_path: Path, int8_path: Path) -> None:
    tmp_path = int8_path.with_suffix(".pre.onnx")
    try:
        quant_pre_process(
            str(fp32_path),
            str(tmp_path),
        )
        quantize_dynamic(
            model_input=str(tmp_path), model_output=str(int8_path), weight_type=QuantType.QInt8
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def print_size_mb(path: Path) -> None:
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  {path.name}: {size_mb:.3f} MB")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    config = ModelConfig()
    model = load_model(config)

    # Dynamic axes tell ONNX Runtime which dimensions can vary at inference time.
    serving_axes = {
        "input_ids": {0: "batch", 1: "seq_len"},
        "attention_mask": {0: "batch", 1: "seq_len"},
        "logits": {0: "batch"},
    }
    inspect_axes = {
        **serving_axes,
        "attentions": {0: "batch", 3: "seq_len", 4: "seq_len"},
    }

    serving_wrapper = ServingWrapper(model)
    export_fp32(
        wrapper=serving_wrapper,
        output_path=FP32_SERVING_PATH,
        config=config,
        dynamic_axes=serving_axes,
        output_names=["logits"],
    )

    inspect_wrapper = InspectWrapper(model)
    export_fp32(
        wrapper=inspect_wrapper,
        output_path=FP32_INSPECT_PATH,
        config=config,
        dynamic_axes=inspect_axes,
        output_names=["logits", "attentions"],
    )

    quantize_to_int8(fp32_path=FP32_SERVING_PATH, int8_path=INT8_SERVING_PATH)

    quantize_to_int8(fp32_path=FP32_INSPECT_PATH, int8_path=INT8_INSPECT_PATH)

    print_size_mb(FP32_SERVING_PATH)
    print_size_mb(FP32_INSPECT_PATH)
    print_size_mb(INT8_SERVING_PATH)
    print_size_mb(INT8_INSPECT_PATH)


if __name__ == "__main__":
    main()
