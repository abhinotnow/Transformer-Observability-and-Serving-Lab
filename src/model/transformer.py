import torch
import torch.nn as nn

from src.model.blocks import Block


class ChinnaBERT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_size: int,
        n_embd: int,
        n_heads: int,
        n_blocks: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_embeddings_table = nn.Embedding(vocab_size, n_embd, padding_idx=0)
        self.position_embeddings_table = nn.Embedding(context_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_heads, n_embd, dropout) for _ in range(n_blocks)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.classification_head = nn.Linear(n_embd, 2)
        self.dropout = nn.Dropout(dropout)
        self.context_size = context_size
        self.vocab_size = vocab_size

    def forward(
        self,
        input_ids: torch.Tensor,  # (B,T)
        attention_mask: torch.Tensor,  # (B,T)
        return_attention: bool = False,
        y=None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        if T > self.context_size:
            raise ValueError("Input exceeds the specified context window size.")
        tok_embds = self.token_embeddings_table(input_ids)  # (B,T,n_embd)
        pos = torch.arange(T, device=input_ids.device)
        pos_embds = self.position_embeddings_table(pos)  # (T, n_embd)
        x = tok_embds + pos_embds
        x = self.dropout(x)
        all_attentions = []
        if return_attention:
            for block in self.blocks:
                x, attn_weights = block(x, attention_mask, return_attention)
                all_attentions.append(attn_weights)
        else:
            for block in self.blocks:
                x = block(x, attention_mask, return_attention)
        x = self.ln_f(x)

        pool_mask = attention_mask.unsqueeze(-1).to(x.dtype)
        x = (x * pool_mask).sum(dim=1) / pool_mask.sum(dim=1).clamp(min=1.0)
        logits = self.classification_head(x)

        return (logits, torch.stack(all_attentions, dim=1)) if return_attention else logits
