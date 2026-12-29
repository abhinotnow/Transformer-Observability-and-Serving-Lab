import pytest
import torch
from src.model.config import DEFAULT_TOKENIZER_PATH, DEFAULT_WEIGHTS_PATH, ModelConfig
from src.model.tokenizer import Tokenizer, preprocess_text
from src.model.transformer import ChinnaBERT


@pytest.fixture(scope="module")
def config() -> ModelConfig:
    return ModelConfig()


@pytest.fixture(scope="module")
def model(config: ModelConfig) -> ChinnaBERT:
    net = ChinnaBERT(
        vocab_size=config.vocab_size,
        context_size=config.context_size,
        n_embd=config.n_embd,
        n_heads=config.n_heads,
        n_blocks=config.n_blocks,
        dropout=config.dropout,
    )
    state_dict = torch.load(DEFAULT_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    net.load_state_dict(state_dict)
    net.eval()
    return net


@pytest.fixture(scope="module")
def tokenizer(config: ModelConfig) -> Tokenizer:
    return Tokenizer(
        model_path=DEFAULT_TOKENIZER_PATH,
        max_length=config.context_size,
        pad_id=config.pad_id,
    )


@pytest.mark.parametrize(("batch_size", "seq_len"), [(1, 16), (2, 32), (4, 64), (1, 256)])
@torch.no_grad()
def test_output_and_attention_shapes(
    model: ChinnaBERT, config: ModelConfig, batch_size: int, seq_len: int
) -> None:
    input_ids = torch.randint(1, config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    logits = model(input_ids, attention_mask)
    assert logits.shape == (batch_size, config.num_classes)

    logits_with_attn, attn = model(input_ids, attention_mask, return_attention=True)
    assert torch.equal(logits, logits_with_attn)
    assert attn.shape == (batch_size, config.n_blocks, config.n_heads, seq_len, seq_len)


@torch.no_grad()
def test_attention_rows_sum_to_one(model: ChinnaBERT) -> None:
    input_ids = torch.tensor([[12, 45, 78, 9, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)

    _, attn = model(input_ids, attention_mask, return_attention=True)
    row_sums = attn.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


@torch.no_grad()
def test_padding_mask_invariance(model: ChinnaBERT) -> None:
    # Two identical sequences that differ ONLY at masked (<pad>) positions.
    input_ids_a = torch.tensor([[12, 45, 78, 9, 0, 0]], dtype=torch.long)
    input_ids_b = torch.tensor([[12, 45, 78, 9, 123, 456]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)

    logits_a, attn_a = model(input_ids_a, attention_mask, return_attention=True)
    logits_b = model(input_ids_b, attention_mask)

    # No attention weight may leak onto <pad> key columns (indices 4 and 5).
    assert torch.equal(attn_a[..., 4:], torch.zeros_like(attn_a[..., 4:]))
    # Mutating masked positions must not alter logits.
    assert torch.allclose(logits_a, logits_b, atol=1e-5)


@torch.no_grad()
def test_determinism_in_eval(model: ChinnaBERT) -> None:
    input_ids = torch.tensor([[5, 19, 42, 7, 88]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    logits_1 = model(input_ids, attention_mask)
    logits_2 = model(input_ids, attention_mask)
    assert torch.equal(logits_1, logits_2)


@torch.no_grad()
def test_no_nan_or_inf(model: ChinnaBERT) -> None:
    input_ids = torch.tensor([[12, 45, 78, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)

    logits, attn = model(input_ids, attention_mask, return_attention=True)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(attn).all()


@torch.no_grad()
def test_rejects_sequence_over_context_size(model: ChinnaBERT, config: ModelConfig) -> None:
    too_long = config.context_size + 1
    input_ids = torch.ones((1, too_long), dtype=torch.long)
    attention_mask = torch.ones((1, too_long), dtype=torch.long)

    with pytest.raises(ValueError):
        model(input_ids, attention_mask)


def test_tokenizer_preprocess_and_empty_guard(tokenizer: Tokenizer) -> None:
    assert preprocess_text("  GREAT <br /><br /> Movie!!  ") == "great movie!!"

    with pytest.raises(ValueError):
        tokenizer.encode("   <br />   ")

    ids, mask, pieces = tokenizer.encode("great movie", pad_to_max=False)
    assert len(ids) == len(mask) == len(pieces)
    assert all(m == 1 for m in mask)
