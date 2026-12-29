import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, n_embd: int, head_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head_size = head_size
        self.n_embd = n_embd
        self.dropout = nn.Dropout(dropout)

        self.keys = nn.Linear(self.n_embd, self.head_size, bias=False)
        self.queries = nn.Linear(self.n_embd, self.head_size, bias=False)
        self.values = nn.Linear(self.n_embd, self.head_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x_shape: (B,T, n_embd)
        keys = self.keys(x)  # (B,T,head_size)
        queries = self.queries(x)  # (B,T,head_size)
        wei = queries @ keys.transpose(-2, -1) * self.head_size**-0.5  # (B,T,T)
        attn_mask = mask.unsqueeze(1)
        wei = wei.masked_fill(attn_mask == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v = self.values(x)  # (B,T,head_size)
        out = wei @ v  # (B,T,head_size)
        out = self.dropout(out)
        if return_attention:
            return (out, wei)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd: int, n_heads: int, head_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, dropout) for _ in range(n_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        out = []
        if return_attention:
            attn_weights = []
            for head in self.heads:
                o, wei = head(x, mask, return_attention)
                out.append(o)
                attn_weights.append(wei)
            out = torch.cat(out, dim=-1)
            out = self.proj(out)
            attn_weights = torch.stack(attn_weights, dim=1)
            return (out, attn_weights)
        else:
            for head in self.heads:
                o = head(x, mask, return_attention)
                out.append(o)
            out = torch.cat(out, dim=-1)
            out = self.proj(out)
            return out
