"""Phase 1 model definitions. Every model is assembled from the shared blocks in blocks.py."""
import torch
import torch.nn as nn

from phase1_transformers.blocks import (
    TransformerEmbedding, TransformerEncoder, TransformerDecoder,
    init_parameters, padding_mask, decoder_self_mask,
)


class EncoderClassifier(nn.Module):
    """BERT-style sequence classifier.

    ids (B, L), first token of every sequence is <cls>
      -> embeddings (B, L, D) -> encoder stack with padding mask (B, L, D)
      -> hidden state of the <cls> position (B, D) -> dropout -> Linear -> logits (B, n_classes)
    """

    def __init__(self, vocab_size, n_classes, d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 max_len=128, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TransformerEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.encoder = TransformerEncoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
        init_parameters(self)

    def forward(self, ids):
        mask = padding_mask(ids, self.pad_id)            # (B, 1, 1, L)
        h = self.encoder(self.embed(ids), mask)          # (B, L, D)
        return self.head(h[:, 0])                        # <cls> position -> (B, n_classes)


class DecoderLM(nn.Module):
    """GPT-style causal language model (decoder stack without cross-attention).

    ids (B, T) -> embeddings (B, T, D) -> decoder stack with causal + padding mask (B, T, D)
      -> lm_head (tied with the token embedding matrix) -> logits (B, T, vocab)
    Position t predicts token t+1, so training uses inputs ids[:, :-1] and targets ids[:, 1:].
    """

    def __init__(self, vocab_size, d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 max_len=128, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TransformerEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.decoder = TransformerDecoder(n_layers, d_model, n_heads, d_ff, dropout, cross_attention=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        init_parameters(self)
        self.lm_head.weight = self.embed.tok.weight      # weight tying: output matrix = embedding matrix

    def forward(self, ids):
        mask = decoder_self_mask(ids, self.pad_id)       # (B, 1, T, T) causal AND not-pad
        return self.lm_head(self.decoder(self.embed(ids), mask))

    @torch.no_grad()
    def next_token_probs(self, ids):
        """ids (1, L) -> probability distribution over the next token (vocab,)."""
        self.eval()
        return torch.softmax(self(ids[:, -self.max_len:])[0, -1], dim=-1)

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=40, temperature=0.8, top_k=20,
                 eos_id=None, banned_ids=()):
        """Autoregressive sampling. prompt_ids (1, L) -> (1, L + generated)."""
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_len:])[:, -1, :] / max(temperature, 1e-6)   # (1, vocab)
            for b in banned_ids:                                                       # never emit these
                logits[:, b] = float("-inf")
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)                  # (1, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and nxt.item() == eos_id:
                break
        return ids


def _blocked_ngram_tokens(seq, n):
    """Tokens that would complete an n-gram already present in seq (used to stop repetition)."""
    if n < 2 or len(seq) < n:
        return set()
    prefix = tuple(seq[-(n - 1):])
    return {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix}


class Seq2SeqTransformer(nn.Module):
    """T5/BART-style encoder-decoder.

    src (B, S) -> src embedding -> encoder with padding mask -> memory (B, S, D)
    tgt_in (B, T) -> tgt embedding -> decoder with causal+padding self-mask and
        cross-attention over memory (masked by the source padding) -> lm_head -> logits (B, T, vocab)
    One shared vocabulary: source embedding, target embedding and output layer share one weight matrix.
    """

    def __init__(self, vocab_size, d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 src_max_len=256, tgt_max_len=64, dropout=0.1, pad_id=0):
        super().__init__()
        self.pad_id, self.tgt_max_len = pad_id, tgt_max_len
        self.src_embed = TransformerEmbedding(vocab_size, d_model, src_max_len, dropout, pad_id)
        self.tgt_embed = TransformerEmbedding(vocab_size, d_model, tgt_max_len, dropout, pad_id)
        self.encoder = TransformerEncoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = TransformerDecoder(n_layers, d_model, n_heads, d_ff, dropout, cross_attention=True)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        init_parameters(self)
        self.tgt_embed.tok.weight = self.src_embed.tok.weight
        self.lm_head.weight = self.src_embed.tok.weight

    def encode(self, src):
        src_mask = padding_mask(src, self.pad_id)                   # (B, 1, 1, S)
        return self.encoder(self.src_embed(src), src_mask), src_mask

    def decode(self, tgt_in, memory, src_mask):
        tgt_mask = decoder_self_mask(tgt_in, self.pad_id)           # (B, 1, T, T)
        return self.lm_head(self.decoder(self.tgt_embed(tgt_in), tgt_mask, memory, src_mask))

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def generate(self, src, bos_id, eos_id, max_new_tokens=40, banned_ids=(), no_repeat_ngram=3):
        """Batched greedy decoding. src (B, S) -> ids (B, 1 + generated) starting with <bos>."""
        self.eval()
        memory, src_mask = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_new_tokens):
            logits = self.decode(ys[:, -self.tgt_max_len:], memory, src_mask)[:, -1, :]    # (B, vocab)
            for b in banned_ids:
                logits[:, b] = float("-inf")
            if no_repeat_ngram:
                for i in range(B):
                    for t in _blocked_ngram_tokens(ys[i].tolist(), no_repeat_ngram):
                        logits[i, t] = float("-inf")
            nxt = logits.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)           # finished rows get pad
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == eos_id)
            if bool(finished.all()):
                break
        return ys
