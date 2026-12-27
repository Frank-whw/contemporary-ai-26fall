"""Hand-written Transformer: classic Post-LN (M3) and Pre-LN + RoPE + RMSNorm + SwiGLU (M4).

No nn.Transformer / nn.MultiheadAttention / F.scaled_dot_product_attention is used.
"""

import math

import torch
from torch import nn

from data import PAD


def sinusoidal_table(max_len, d_model):
    pos = torch.arange(max_len).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    table = torch.zeros(max_len, d_model)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq)
    return table


class Rotary(nn.Module):
    """RoPE (Su et al., 2021): rotate each (even, odd) channel pair of q/k by position * theta_i."""

    def __init__(self, head_dim, max_len=512, base=10000.0):
        super().__init__()
        inv_freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.arange(max_len).float().unsqueeze(1) * inv_freq
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        # x (B, H, L, Dh)
        cos, sin = self.cos[: x.size(2)], self.sin[: x.size(2)]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout, rotary=None):
        super().__init__()
        self.h, self.dk = n_head, d_model // n_head
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.rotary = rotary
        self.weights = None

    def forward(self, query, key_value, mask):
        """mask is bool, broadcastable to (B, H, Lq, Lk); True means the key may be attended."""
        b = query.size(0)
        q = self.w_q(query).view(b, -1, self.h, self.dk).transpose(1, 2)
        k = self.w_k(key_value).view(b, -1, self.h, self.dk).transpose(1, 2)
        v = self.w_v(key_value).view(b, -1, self.h, self.dk).transpose(1, 2)
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        self.weights = weights.detach()
        out = (self.drop(weights) @ v).transpose(1, 2).reshape(b, -1, self.h * self.dk)
        return self.w_o(out)


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ReluFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class SwiGLU(nn.Module):
    """FFN(x) = W_2 (SiLU(W_1 x) * W_3 x) (Shazeer, 2020), bias-free as in LLaMA-style blocks."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.drop(nn.functional.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    """One encoder (cross=False) or decoder (cross=True) layer in Post-LN or Pre-LN arrangement."""

    def __init__(self, d_model, n_head, d_ff, dropout, *, cross, modern, rotary):
        super().__init__()
        norm = (lambda: RMSNorm(d_model)) if modern else (lambda: nn.LayerNorm(d_model))
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout, rotary)
        self.cross_attn = MultiHeadAttention(d_model, n_head, dropout) if cross else None
        self.ffn = (SwiGLU if modern else ReluFFN)(d_model, d_ff, dropout)
        self.norms = nn.ModuleList(norm() for _ in range(3 if cross else 2))
        self.drop = nn.Dropout(dropout)
        self.pre_ln = modern

    def _sublayer(self, x, norm, fn):
        if self.pre_ln:
            return x + self.drop(fn(norm(x)))
        return norm(x + self.drop(fn(x)))

    def forward(self, x, self_mask, memory=None, memory_mask=None):
        x = self._sublayer(x, self.norms[0], lambda y: self.self_attn(y, y, self_mask))
        if self.cross_attn is not None:
            x = self._sublayer(x, self.norms[1], lambda y: self.cross_attn(y, memory, memory_mask))
        return self._sublayer(x, self.norms[-1], self.ffn)


class Seq2SeqTransformer(nn.Module):
    def __init__(self, embed, *, n_head=4, d_ff=1024, layers=3, dropout=0.1, modern=False, max_len=512):
        super().__init__()
        d = embed.embedding_dim
        self.embed, self.d_model, self.modern = embed, d, modern
        rotary = Rotary(d // n_head, max_len) if modern else None
        if not modern:
            self.register_buffer("pe", sinusoidal_table(max_len, d), persistent=False)
        kw = dict(n_head=n_head, d_ff=d_ff, dropout=dropout, modern=modern, rotary=rotary)
        self.enc = nn.ModuleList(Block(d, cross=False, **kw) for _ in range(layers))
        self.dec = nn.ModuleList(Block(d, cross=True, **kw) for _ in range(layers))
        self.enc_norm = RMSNorm(d) if modern else nn.Identity()
        self.dec_norm = RMSNorm(d) if modern else nn.Identity()
        self.out_bias = nn.Parameter(torch.zeros(embed.num_embeddings))
        self.drop = nn.Dropout(dropout)

    def _embed(self, tokens):
        x = self.embed(tokens) * math.sqrt(self.d_model)
        if not self.modern:
            x = x + self.pe[: tokens.size(1)]
        return self.drop(x)

    def encode(self, src):
        src_mask = (src != PAD)[:, None, None, :]
        x = self._embed(src)
        for layer in self.enc:
            x = layer(x, src_mask)
        return {"memory": self.enc_norm(x), "src_mask": src_mask, "ys": src.new_zeros(src.size(0), 0)}

    def decode(self, state, tgt_in):
        t = tgt_in.size(1)
        causal = torch.ones(t, t, dtype=torch.bool, device=tgt_in.device).tril()
        self_mask = causal[None, None] & (tgt_in != PAD)[:, None, None, :]
        x = self._embed(tgt_in)
        for layer in self.dec:
            x = layer(x, self_mask, state["memory"], state["src_mask"])
        return self.dec_norm(x) @ self.embed.weight.t() + self.out_bias

    def cross_attention(self):
        """Cross-attention maps of the last forward pass, shape (layers, B, H, T, S)."""
        return torch.stack([layer.cross_attn.weights for layer in self.dec])

    def forward(self, src, tgt_in, tf_ratio=1.0, return_attn=False):
        logits = self.decode(self.encode(src), tgt_in)
        return (logits, self.cross_attention()) if return_attn else logits

    def step(self, state, prev):
        ys = torch.cat([state["ys"], prev.unsqueeze(1)], 1)
        logits = self.decode(state, ys)[:, -1]
        return logits, {**state, "ys": ys}

    @staticmethod
    def reorder(state, idx):
        return {key: value.index_select(0, idx) for key, value in state.items()}
