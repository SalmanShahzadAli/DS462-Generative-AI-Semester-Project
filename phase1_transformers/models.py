"""Phase 1 model definitions. Every model is assembled from the shared blocks in blocks.py."""
import torch.nn as nn

from phase1_transformers.blocks import (
    TransformerEmbedding, TransformerEncoder, init_parameters, padding_mask,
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
