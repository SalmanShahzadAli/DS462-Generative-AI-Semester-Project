"""Word-level tokenizer written from scratch (Phase 1).

No external tokenizer library is used: text is lower-cased, split with a regex,
and mapped to integer ids through a vocabulary built from the training corpus.
Special ids are fixed so every model agrees on them:
    0 <pad>   1 <unk>   2 <bos>   3 <eos>   4 <cls>
"""
import json
import re
from collections import Counter

PAD, UNK, BOS, EOS, CLS = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>"
SPECIALS = [PAD, UNK, BOS, EOS, CLS]

# numbers (with optional decimals) | words (with optional apostrophe part) | any other single symbol
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?|[^\sa-z\d]")


def basic_tokenize(text):
    return _TOKEN_RE.findall(text.lower())


class SimpleTokenizer:
    def __init__(self, vocab=None):
        self.itos = list(vocab) if vocab else list(SPECIALS)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    # ids of the special tokens
    pad_id, unk_id, bos_id, eos_id, cls_id = 0, 1, 2, 3, 4

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, texts, max_size=8000, min_freq=2):
        """Keep the most frequent words (at least min_freq occurrences), up to max_size entries."""
        counter = Counter()
        for t in texts:
            counter.update(basic_tokenize(t))
        words = [w for w, c in counter.most_common() if c >= min_freq and w not in SPECIALS]
        words = words[: max_size - len(SPECIALS)]
        return cls(SPECIALS + words)

    def encode(self, text, max_len=None, add_cls=False, add_bos=False, add_eos=False):
        ids = [self.stoi.get(t, self.unk_id) for t in basic_tokenize(text)]
        prefix = ([self.cls_id] if add_cls else []) + ([self.bos_id] if add_bos else [])
        suffix = [self.eos_id] if add_eos else []
        if max_len is not None:  # truncate the body so the special tokens always fit
            ids = ids[: max(0, max_len - len(prefix) - len(suffix))]
        return prefix + ids + suffix

    def decode(self, ids, skip_special=True):
        toks = [self.itos[i] for i in ids if 0 <= i < len(self.itos)]
        if skip_special:
            toks = [t for t in toks if t not in SPECIALS]
        return " ".join(toks)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


def pad_batch(seqs, pad_id=0, max_len=None):
    """List of id-lists -> LongTensor (B, L) padded on the right with pad_id."""
    import torch

    L = max(len(s) for s in seqs)
    if max_len is not None:
        L = min(L, max_len)
    out = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:L]
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out
