"""Shared Transformer building blocks (Phase 1), written from scratch in PyTorch.

The same blocks are reused by all three variants:
    Encoder-only  : TransformerEncoder
    Decoder-only  : TransformerDecoder(cross_attention=False)
    Encoder-Decoder: TransformerEncoder + TransformerDecoder(cross_attention=True)

Layout follows the pre-LayerNorm layout used in Harvard NLP's "The Annotated
Transformer" and Karpathy's minGPT (both are cited in the report):
    x = x + Dropout(Sublayer(LayerNorm(x)))

Mask convention everywhere: boolean tensor, True = this key position MAY be attended to.
Notation: B batch, S source length, T target length, D d_model, H heads, d_k = D / H.
"""
import math

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------- masks
def padding_mask(ids, pad_id):
    """(B, L) token ids -> (B, 1, 1, L) bool. True where the token is real (not <pad>).
    Broadcasts over heads and over query positions."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(size, device=None):
    """(1, 1, T, T) lower-triangular bool. Query i may attend to keys j <= i only."""
    m = torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))
    return m.unsqueeze(0).unsqueeze(0)


def decoder_self_mask(tgt_ids, pad_id):
    """(B, T) -> (B, 1, T, T): causal mask AND padding mask of the target keys."""
    return padding_mask(tgt_ids, pad_id) & causal_mask(tgt_ids.size(1), tgt_ids.device)


# ------------------------------------------------------------------------ embeddings
class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding: PE[pos, 2i] = sin(pos / 10000^(2i/D)), PE[pos, 2i+1] = cos(...)."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sin/cos pairs"
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)                  # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # (D/2,)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))                                  # (1, max_len, D)

    def forward(self, x):                                                            # x: (B, L, D)
        return x + self.pe[:, : x.size(1)]


class TransformerEmbedding(nn.Module):
    """Token embedding (scaled by sqrt(D)) + positional encoding + dropout. (B, L) -> (B, L, D)."""

    def __init__(self, vocab_size, d_model, max_len, dropout=0.1, pad_id=0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

    def forward(self, ids):
        return self.drop(self.pos(self.tok(ids) * self.scale))


# ----------------------------------------------------------------------- attention
class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention.

    forward(query (B,Lq,D), key (B,Lk,D), value (B,Lk,D), mask broadcastable to (B,H,Lq,Lk))
        -> (output (B,Lq,D), attention weights (B,H,Lq,Lk))
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x):
        """(B, L, D) -> (B, H, L, d_k)"""
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        B, Lq, D = query.shape
        q = self._split(self.w_q(query))                                  # (B, H, Lq, d_k)
        k = self._split(self.w_k(key))                                    # (B, H, Lk, d_k)
        v = self._split(self.w_v(value))                                  # (B, H, Lk, d_k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)            # (B, H, Lq, Lk)
        if mask is not None:                                              # blocked positions -> ~ -inf
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)                              # rows sum to 1
        ctx = self.drop(attn) @ v                                         # (B, H, Lq, d_k)
        ctx = ctx.transpose(1, 2).contiguous().view(B, Lq, D)            # concat heads -> (B, Lq, D)
        return self.w_o(ctx), attn


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D -> d_ff) -> ReLU -> Dropout -> Linear(d_ff -> D)."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------------ layers
class EncoderLayer(nn.Module):
    """Self-attention (bidirectional) + FFN, each with residual connection and LayerNorm."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, h, src_mask)[0])
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    """Masked self-attention [+ cross-attention over encoder memory] + FFN.
    cross_attention=False gives a GPT-style block; True gives a T5/BART-style decoder block."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, cross_attention=True):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout) if cross_attention else None
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model) if cross_attention else None
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, memory=None, memory_mask=None):
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, h, h, self_mask)[0])
        if self.cross_attn is not None:
            assert memory is not None, "cross-attention needs encoder memory"
            h = self.norm2(x)                                             # queries from decoder,
            x = x + self.drop(self.cross_attn(h, memory, memory, memory_mask)[0])  # keys/values from encoder
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


# ------------------------------------------------------------------------ stacks
class TransformerEncoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, src_mask):                                       # x: (B, S, D)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class TransformerDecoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1, cross_attention=True):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout, cross_attention) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, self_mask, memory=None, memory_mask=None):       # x: (B, T, D)
        for layer in self.layers:
            x = layer(x, self_mask, memory, memory_mask)
        return self.norm(x)


def init_parameters(model):
    """Xavier-uniform for every weight matrix; biases/LayerNorm keep their defaults."""
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
