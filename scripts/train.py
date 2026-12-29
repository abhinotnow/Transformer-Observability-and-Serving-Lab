"""Clean training script for chinna_BERT using the exact serving model & tokenizer.

Keeps identical architecture and SentencePiece preprocessing so there is zero
training/serving skew. Saves the best validation-loss checkpoint to
models/scratch_transformer.pth.
"""

import csv
import random
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F
from src.model.config import DEFAULT_TOKENIZER_PATH, DEFAULT_WEIGHTS_PATH, ModelConfig
from src.model.tokenizer import preprocess_text
from src.model.transformer import ChinnaBERT

DATA_PATH = Path("data/IMDB_Dataset.csv")
BATCH_SIZE = 32
MAX_ITERS = 6000
EVAL_INTERVAL = 500
EVAL_ITERS = 25
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
SEED = 42


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_dataset(
    data_path: Path,
    sp: spm.SentencePieceProcessor,
    context_size: int,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    print(f"Loading & tokenizing {data_path}…")
    pos_x: list[list[int]] = []
    neg_x: list[list[int]] = []

    with data_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cleaned = preprocess_text(row["review"])
            ids = sp.encode(cleaned, out_type=int)[:context_size]
            if not ids:
                continue
            padded = ids + [pad_id] * (context_size - len(ids))
            if row["sentiment"] == "positive":
                pos_x.append(padded)
            else:
                neg_x.append(padded)

    rng = random.Random(SEED)
    rng.shuffle(pos_x)
    rng.shuffle(neg_x)

    # Stratified 80/20 split (no scikit-learn needed).
    pos_cut = int(len(pos_x) * 0.8)
    neg_cut = int(len(neg_x) * 0.8)

    train_pairs = [(x, 1) for x in pos_x[:pos_cut]] + [(x, 0) for x in neg_x[:neg_cut]]
    test_pairs = [(x, 1) for x in pos_x[pos_cut:]] + [(x, 0) for x in neg_x[neg_cut:]]
    rng.shuffle(train_pairs)
    rng.shuffle(test_pairs)

    x_train = torch.tensor([p[0] for p in train_pairs], dtype=torch.long)
    y_train = torch.tensor([p[1] for p in train_pairs], dtype=torch.long)
    x_test = torch.tensor([p[0] for p in test_pairs], dtype=torch.long)
    y_test = torch.tensor([p[1] for p in test_pairs], dtype=torch.long)
    print(f"Split ready: train={len(x_train)}, test={len(x_test)}")
    return x_train, y_train, x_test, y_test


def sample_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.randint(0, len(x), (batch_size,))
    xb = x[idx]
    yb = y[idx]
    mask = (xb != pad_id).long()
    return xb.to(device), yb.to(device), mask.to(device)


@torch.no_grad()
def evaluate(
    model: ChinnaBERT,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int,
    pad_id: int,
    device: str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for i in range(0, len(x_test), batch_size):
        xb = x_test[i : i + batch_size]
        yb = y_test[i : i + batch_size]
        mask = (xb != pad_id).long()
        xb, yb, mask = xb.to(device), yb.to(device), mask.to(device)
        logits = model(xb, mask)
        total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += len(yb)
    model.train()
    return total_loss / total, correct / total


def main() -> None:
    torch.manual_seed(SEED)
    device = pick_device()
    config = ModelConfig()
    print(f"Training chinna_BERT on device={device} ({MAX_ITERS} steps, bs={BATCH_SIZE})")

    sp = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
    x_train, y_train, x_test, y_test = load_dataset(
        DATA_PATH, sp, config.context_size, config.pad_id
    )

    model = ChinnaBERT(
        vocab_size=config.vocab_size,
        context_size=config.context_size,
        n_embd=config.n_embd,
        n_heads=config.n_heads,
        n_blocks=config.n_blocks,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    t0 = time.perf_counter()

    model.train()
    for step in range(1, MAX_ITERS + 1):
        xb, yb, mask = sample_batch(x_train, y_train, BATCH_SIZE, config.pad_id, device)
        logits = model(xb, mask)
        loss = F.cross_entropy(logits, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % EVAL_INTERVAL == 0 or step == MAX_ITERS:
            val_loss, val_acc = evaluate(model, x_test, y_test, 128, config.pad_id, device)
            elapsed = time.perf_counter() - t0
            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                DEFAULT_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), DEFAULT_WEIGHTS_PATH)
                marker = "  [saved best]"
            print(
                f"step {step:5d}/{MAX_ITERS} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.2%} | {elapsed:.1f}s{marker}"
            )

    print(f"\nDone! Best val_loss={best_val_loss:.4f} saved to {DEFAULT_WEIGHTS_PATH}")
    print(
        "Next: uv run python -m scripts.export_onnx && "
        "uv run python -m scripts.benchmark && uv run pytest -v"
    )


if __name__ == "__main__":
    main()
