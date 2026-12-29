import re
from pathlib import Path

import sentencepiece as spm

from src.model.config import DEFAULT_TOKENIZER_PATH


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class Tokenizer:
    def __init__(
        self,
        model_path: Path | str = DEFAULT_TOKENIZER_PATH,
        max_length: int = 256,
        pad_id: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_length = max_length
        self.pad_id = pad_id
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(self.model_path))

    def encode(self, text: str, pad_to_max: bool = False) -> tuple[list[int], list[int], list[str]]:
        cleaned = preprocess_text(text)
        ids = self.tokenizer.encode(cleaned, out_type=int)
        pieces = self.tokenizer.encode(cleaned, out_type=str)
        if len(ids) == 0:
            raise ValueError("Tokenized ids must not be empty.")
        ids = ids[: self.max_length]
        pieces = pieces[: self.max_length]
        mask = [1] * len(ids)
        if pad_to_max:
            pad_len = max(0, self.max_length - len(ids))
            ids.extend([self.pad_id] * pad_len)
            mask.extend([0] * pad_len)
            pieces.extend(["<pad>"] * pad_len)
        return (ids, mask, pieces)
