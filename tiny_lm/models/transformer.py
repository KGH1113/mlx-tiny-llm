import mlx.core as mx
import mlx.nn as nn
import numpy as np


class CausalSelfAttention(nn.Module):
  def __init__(self, dim: int, num_heads: int, context_size: int, dropout: float):
    super().__init__()

    assert dim % num_heads == 0

    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.scale = self.head_dim ** -0.5

    self.q_proj = nn.Linear(dim, dim, bias=False)
    self.k_proj = nn.Linear(dim, dim, bias=False)
    self.v_proj = nn.Linear(dim, dim, bias=False)
    self.out_proj = nn.Linear(dim, dim, bias=False)

    mask = np.triu(np.ones((context_size, context_size), dtype=np.float32), k=1)
    mask = np.where(mask == 1, -1e9, 0.0)
    self.mask = mx.array(mask)

    self.dropout = nn.Dropout(dropout)

  def __call__(self, x):
    b, t, c = x.shape

    q = self.q_proj(x)
    k = self.k_proj(x)
    v = self.v_proj(x)

    q = q.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
    k = k.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
    v = v.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    att = (q @ k.transpose(0, 1, 3, 2)) * self.scale
    att = att + self.mask[:t, :t]
    att = mx.softmax(att, axis=-1)
    att = self.dropout(att)

    y = att @ v
    y = y.transpose(0, 2, 1, 3).reshape(b, t, c)

    return self.out_proj(y)


class FeedForward(nn.Module):
  def __init__(self, dim: int, dropout: float):
    super().__init__()

    self.net = nn.Sequential(
      nn.Linear(dim, 4 * dim),
      nn.GELU(),
      nn.Linear(4 * dim, dim),
      nn.Dropout(dropout),
    )

  def __call__(self, x):
    return self.net(x)


class Block(nn.Module):
  def __init__(self, dim: int, num_heads: int, context_size: int, dropout: float):
    super().__init__()

    self.ln1 = nn.LayerNorm(dim)
    self.attn = CausalSelfAttention(dim, num_heads, context_size, dropout)
    self.ln2 = nn.LayerNorm(dim)
    self.ff = FeedForward(dim, dropout)

  def __call__(self, x):
    x = x + self.attn(self.ln1(x))
    x = x + self.ff(self.ln2(x))
    return x


class TinyTransformerLM(nn.Module):
  def __init__(
    self,
    vocab_size: int,
    context_size: int,
    dim: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
  ):
    super().__init__()

    self.context_size = context_size

    self.token_embedding = nn.Embedding(vocab_size, dim)
    self.position_embedding = nn.Embedding(context_size, dim)

    self.blocks = [
      Block(dim, num_heads, context_size, dropout)
      for _ in range(num_layers)
    ]

    self.ln_f = nn.LayerNorm(dim)
    self.head = nn.Linear(dim, vocab_size, bias=False)

  def __call__(self, idx):
    _, t = idx.shape

    tok_emb = self.token_embedding(idx)
    pos = mx.arange(t)
    pos_emb = self.position_embedding(pos)

    x = tok_emb + pos_emb

    for block in self.blocks:
      x = block(x)

    x = self.ln_f(x)
    return self.head(x)
