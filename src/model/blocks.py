import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention


class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out


class Block(nn.Module):
    def __init__(self, n_heads: int, n_embd: int, dropout: float = 0.1) -> None:
        super().__init__()
        head_size = n_embd // n_heads
        self.sa = MultiHeadAttention(
            n_embd=n_embd, head_size=head_size, dropout=dropout, n_heads=n_heads
        )
        self.ffwd = FeedForward(n_embd=n_embd, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            sa_out, attn_weights = self.sa(self.ln1(x), mask, return_attention)
            x = x + sa_out
            x = x + self.ffwd(self.ln2(x))
            return x, attn_weights
        else:
            x = x + self.sa(self.ln1(x), mask, return_attention)
            x = x + self.ffwd(self.ln2(x))
            return x
