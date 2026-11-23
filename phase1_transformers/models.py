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
