import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import onnxruntime as ort
import torch

from src.model.config import DEFAULT_TOKENIZER_PATH, DEFAULT_WEIGHTS_PATH, ModelConfig
from src.model.tokenizer import Tokenizer
from src.model.transformer import ChinnaBERT

BackendName = Literal["pytorch", "onnx_fp32", "onnx_int8"]
LabelName = Literal["negative", "positive"]
LABELS: tuple[LabelName, ...] = ("negative", "positive")
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
device = "cpu"


@dataclass(frozen=True)
class InspectResult:
    """Structured output returned by every serving backend on inspect()."""

    backend: BackendName
    text: str
    tokens: list[str]
    seq_len: int
    logits: list[float]
    probabilities: list[float]
    predicted_label: LabelName
    attentions: list[list[list[list[float]]]]  # (n_blocks, n_heads, T, T)
    timings_ms: dict[str, float]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last dimension of a 1D numpy array."""
    max_norm = logits - np.max(logits)
    exp = np.exp(max_norm)
    probs = exp / np.sum(exp)
    return probs


def build_inspect_result(
    backend: BackendName,
    text: str,
    tokens: list[str],
    logits_1d: np.ndarray,
    attentions_4d: np.ndarray,
    tokenize_ms: float,
    forward_ms: float,
    postprocess_start: float,
) -> InspectResult:
    """Shared output-shaping & timing helper used by all three runners."""

    probs = softmax_np(logits_1d)
    predicted_label = LABELS[int(np.argmax(probs))]
    logits_1d_list = logits_1d.tolist()
    probs_list = probs.tolist()
    attentions_4d_list = attentions_4d.tolist()
    postprocess_ms = (time.perf_counter() - postprocess_start) * 1000.0
    total_ms = tokenize_ms + forward_ms + postprocess_ms
    return InspectResult(
        backend=backend,
        text=text,
        tokens=tokens,
        seq_len=len(tokens),
        logits=logits_1d_list,
        probabilities=probs_list,
        predicted_label=predicted_label,
        attentions=attentions_4d_list,
        timings_ms={
            "tokenize_ms": tokenize_ms,
            "forward_ms": forward_ms,
            "postprocess_ms": postprocess_ms,
            "total_ms": total_ms,
        },
    )


class ModelRunner(Protocol):
    """Common interface implemented by PyTorch and ONNX Runtime runners."""

    backend: BackendName

    def forward(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray: ...

    def inspect(self, text: str) -> InspectResult: ...


class PyTorchRunner:
    """Runs ChinnaBERT in PyTorch eager mode on CPU (FP32)."""

    backend: BackendName = "pytorch"

    def __init__(
        self,
        config: ModelConfig,
        weights_path: Path = DEFAULT_WEIGHTS_PATH,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    ) -> None:
        self.config = config
        self.tokenizer = Tokenizer(
            model_path=tokenizer_path,
            max_length=config.context_size,
            pad_id=config.pad_id,
        )

        self.model: ChinnaBERT = ChinnaBERT(
            vocab_size=config.vocab_size,
            context_size=config.context_size,
            n_embd=config.n_embd,
            n_heads=config.n_heads,
            n_blocks=config.n_blocks,
            dropout=config.dropout,
        )
        self.model.to(device)

        state_dict = torch.load(
            weights_path,
            map_location=device,
            weights_only=True,
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def forward(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        input_ids_tensors = torch.tensor(input_ids, dtype=torch.long)
        attention_mask_tensors = torch.tensor(attention_mask, dtype=torch.long)
        outputs = self.model(
            input_ids_tensors,
            attention_mask_tensors,
        )
        return outputs.numpy()

    @torch.no_grad()
    def inspect(self, text: str) -> InspectResult:
        t0 = time.perf_counter()
        ids, mask, pieces = self.tokenizer.encode(text)
        tokenize_ms = (time.perf_counter() - t0) * 1000.0

        input_ids_tensor = torch.tensor([ids], dtype=torch.long)
        attention_mask_tensor = torch.tensor([mask], dtype=torch.long)

        t0 = time.perf_counter()
        logits, attention = self.model(
            input_ids_tensor,
            attention_mask_tensor,
            return_attention=True,
        )
        forward_ms = (time.perf_counter() - t0) * 1000.0

        postprocess_start = time.perf_counter()
        return build_inspect_result(
            backend=self.backend,
            text=text,
            tokens=pieces,
            logits_1d=logits[0].numpy(),
            attentions_4d=attention[0].numpy(),
            tokenize_ms=tokenize_ms,
            forward_ms=forward_ms,
            postprocess_start=postprocess_start,
        )


class OnnxRunner:
    """Runs exported ONNX graphs on CPUExecutionProvider (FP32 or INT8)."""

    def __init__(
        self,
        backend: Literal["onnx_fp32", "onnx_int8"],
        serving_path: Path,
        inspect_path: Path,
        config: ModelConfig,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    ) -> None:
        self.backend: BackendName = backend
        self.config = config
        self.tokenizer = Tokenizer(
            model_path=tokenizer_path,
            max_length=config.context_size,
            pad_id=config.pad_id,
        )
        self.serving_session = ort.InferenceSession(
            str(serving_path), providers=["CPUExecutionProvider"]
        )
        self.inspect_session = ort.InferenceSession(
            str(inspect_path), providers=["CPUExecutionProvider"]
        )

    def forward(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        (logits,) = self.serving_session.run(
            None,
            {
                "input_ids": input_ids.astype(np.int64),
                "attention_mask": attention_mask.astype(np.int64),
            },
        )
        return np.asarray(logits)

    def inspect(self, text: str) -> InspectResult:
        t0 = time.perf_counter()
        ids, mask, pieces = self.tokenizer.encode(text)
        tokenize_ms = (time.perf_counter() - t0) * 1000.0

        input_ids_np = np.array([ids], dtype=np.int64)
        attention_mask_np = np.array([mask], dtype=np.int64)

        t0 = time.perf_counter()
        logits, attention = self.inspect_session.run(
            None,
            {"input_ids": input_ids_np, "attention_mask": attention_mask_np},
        )
        forward_ms = (time.perf_counter() - t0) * 1000.0

        logits_arr = np.asarray(logits)
        attention_arr = np.asarray(attention)

        postprocess_start = time.perf_counter()
        return build_inspect_result(
            backend=self.backend,
            text=text,
            tokens=pieces,
            logits_1d=logits_arr[0],
            attentions_4d=attention_arr[0],
            tokenize_ms=tokenize_ms,
            forward_ms=forward_ms,
            postprocess_start=postprocess_start,
        )


def create_runner(
    backend: BackendName,
    config: ModelConfig,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> ModelRunner:
    """Factory that constructs the requested serving backend."""
    match backend:
        case "pytorch":
            return PyTorchRunner(
                config=config,
                weights_path=weights_path,
                tokenizer_path=tokenizer_path,
            )
        case "onnx_fp32":
            return OnnxRunner(
                backend="onnx_fp32",
                serving_path=artifacts_dir / "chinna_bert_fp32.onnx",
                inspect_path=artifacts_dir / "chinna_bert_inspect_fp32.onnx",
                config=config,
                tokenizer_path=tokenizer_path,
            )
        case "onnx_int8":
            return OnnxRunner(
                backend="onnx_int8",
                serving_path=artifacts_dir / "chinna_bert_int8.onnx",
                inspect_path=artifacts_dir / "chinna_bert_inspect_int8.onnx",
                config=config,
                tokenizer_path=tokenizer_path,
            )
        case _:
            raise ValueError(f"Unsupported backend: {backend}")
