import torch 
import torch.nn as nn
from torch.nn import functional as F

class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.head_size = head_size
        self.keys = nn.Linear(n_embd, head_size, bias = False)
        self.queries = nn.Linear(n_embd, head_size, bias = False)
        self.values = nn.Linear(n_embd, head_size, bias = False)
        self.dropout = nn.Dropout(0.1)

    def forward(self,x, mask):
        #X shape: (B,T,n_embd)
        B,T,C = x.shape
        k = self.keys(x) #(B,T,head_size)
        q = self.queries(x) #(B,T,head_size)
        wei = q @ k.transpose(-2,-1) * self.head_size**-0.5 # (B,T,T)
        attn_mask = mask.unsqueeze(1)
        wei = wei.masked_fill(attn_mask == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v = self.values(x) #(B,T,head_size)
        out = wei@v #(B,T,head_size)
        out = self.dropout(out)
        return out 
    
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size) for _ in range(n_heads)]
        )
        self.proj = nn.Linear(n_embd,n_embd)

    def forward(self,x, mask):
        out = torch.cat(
            [h(x,mask) for h in self.heads], dim = -1
        ) # (B,T, head_size*num_heads) (head_size*num_heads = n_embd)
        out = self.proj(out) 
        return out
    
class FeedForward(nn.Module):
    def __init__(self,n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(0.1)
        )

    
    def forward(self,x):
        return self.net(x) # (B,T,n_embd)

class Block(nn.Module):
    def __init__(self, n_heads, n_embd):
        super().__init__()
        head_size = n_embd//n_heads
        self.sa = MultiHeadAttention(n_embd, n_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self,x, mask):
        # x shape: (B,T,n_embd)
        x = x + self.sa(self.ln1(x), mask) # (B,T,n_embd)
        x = x + self.ffwd(self.ln2(x)) # (B,T,n_embd)
        return x

#Model class
class chinna_BERT(nn.Module):
    def __init__(self, vocab_size, context_size, n_embd, n_heads, n_block):
        super().__init__()
        self.token_embeddings_table = nn.Embedding(vocab_size, n_embd, padding_idx = 0)
        self.position_embeddings_table = nn.Embedding(context_size, n_embd)
        self.blocks = nn.ModuleList(
            [Block(n_heads, n_embd) for _ in range(n_block)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.classification_head = nn.Linear(n_embd, 2)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self,mask, x, y=None):
        B,T = x.shape
        tok_embds = self.token_embeddings_table(x) # (B,T,n_embd)
        pos_embds = self.position_embeddings_table(torch.arange(T, device = x.device)) # (T,n_embd)
        x = tok_embds + pos_embds # (B,T,n_embd)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x,mask) # (B,T,n_embd)
        x = self.ln_f(x) #  (B,T, n_embd)

        pool_mask = mask.unsqueeze(-1) # (B,T) --> (B,T,1)
        x = x*pool_mask # set pad embeddings to zero
        x = x.sum(dim=1)
        x = x/(pool_mask.sum(dim=1)) #these two lines do average across only real tokens
        logits = self.classification_head(x)

        if y is None:
            loss = None
        else:
            loss = F.cross_entropy(logits, y)
        return logits, loss

