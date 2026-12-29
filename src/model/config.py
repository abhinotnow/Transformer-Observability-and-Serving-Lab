from dataclasses import dataclass
from pathlib import Path

DEFAULT_WEIGHTS_PATH = Path("models/scratch_transformer.pth")
DEFAULT_TOKENIZER_PATH = Path("models/sentencepiece.model")


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters matching the trained chinna_BERT checkpoint."""

    vocab_size: int = 8000
    context_size: int = 256
    n_embd: int = 64
    n_heads: int = 4
    n_blocks: int = 2
    num_classes: int = 2
    pad_id: int = 0
    dropout: float = 0.1

    @property
    def head_size(self) -> int:
        if self.n_embd % self.n_heads != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_heads ({self.n_heads})"
            )
        return self.n_embd // self.n_heads
