"""Sanity tests for the Phase 1 building blocks.
Run from the repo root:   python -m phase1_transformers.test_blocks
"""
import torch
import torch.nn.functional as F

from phase1_transformers.blocks import (
    MultiHeadAttention, TransformerEmbedding, TransformerEncoder, TransformerDecoder,
    causal_mask, padding_mask, decoder_self_mask,
)
from phase1_transformers.tokenizer import SimpleTokenizer, pad_batch

torch.manual_seed(0)
B, S, T, D, H, FF, V, PAD = 3, 10, 8, 64, 4, 128, 50, 0


def _padded_batch(lengths, L, vocab=V):
    ids = torch.randint(1, vocab, (len(lengths), L))
    for i, n in enumerate(lengths):
        ids[i, n:] = PAD
    return ids


def test_attention_matches_torch_reference():
    mha = MultiHeadAttention(D, H, dropout=0.0).eval()
    x, mask = torch.randn(B, S, D), causal_mask(S)
    out, _ = mha(x, x, x, mask)
    q, k, v = (mha._split(w(x)) for w in (mha.w_q, mha.w_k, mha.w_v))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = mha.w_o(ref.transpose(1, 2).reshape(B, S, D))
    assert torch.allclose(out, ref, atol=1e-5)


def test_attention_rows_sum_to_one_and_masked_is_zero():
    mha = MultiHeadAttention(D, H, dropout=0.0).eval()
    x, mask = torch.randn(B, S, D), causal_mask(S)
    _, attn = mha(x, x, x, mask)
    assert attn.shape == (B, H, S, S)
    assert torch.allclose(attn.sum(-1), torch.ones(B, H, S), atol=1e-5)
    assert attn.masked_select(~mask.expand_as(attn)).max() < 1e-6


def test_decoder_only_is_causal():
    emb = TransformerEmbedding(V, D, 32, 0.0, PAD).eval()
    dec = TransformerDecoder(2, D, H, FF, 0.0, cross_attention=False).eval()
    ids = torch.randint(1, V, (B, T))
    out1 = dec(emb(ids), decoder_self_mask(ids, PAD))
    ids2 = ids.clone()
    ids2[:, 5:] = torch.randint(1, V, (B, T - 5))            # change only the future
    out2 = dec(emb(ids2), decoder_self_mask(ids2, PAD))
    assert out1.shape == (B, T, D)
    assert torch.allclose(out1[:, :5], out2[:, :5], atol=1e-5)   # past unaffected
    assert not torch.allclose(out1[:, 5:], out2[:, 5:], atol=1e-5)  # future does change


def test_encoder_padding_is_ignored():
    emb = TransformerEmbedding(V, D, 32, 0.0, PAD).eval()
    enc = TransformerEncoder(2, D, H, FF, 0.0).eval()
    ids = _padded_batch([10, 7, 4], S)
    mask = padding_mask(ids, PAD)
    out = enc(emb(ids), mask)
    # (a) garbage in the padded slots must not change real positions
    ids_garbage = ids.clone()
    ids_garbage[ids == PAD] = torch.randint(1, V, (int((ids == PAD).sum()),))
    out_g = enc(emb(ids_garbage), mask)
    assert torch.allclose(out[:, :4], out_g[:, :4], atol=1e-5)
    assert torch.allclose(out[1, :7], out_g[1, :7], atol=1e-5)
    # (b) a sequence padded in a batch equals the same sequence run alone
    alone = ids[1:2, :7]
    out_alone = enc(emb(alone), padding_mask(alone, PAD))
    assert torch.allclose(out[1:2, :7], out_alone, atol=1e-5)


def test_encoder_decoder_cross_attention():
    emb_s = TransformerEmbedding(V, D, 32, 0.0, PAD).eval()
    emb_t = TransformerEmbedding(V, D, 32, 0.0, PAD).eval()
    enc = TransformerEncoder(2, D, H, FF, 0.0).eval()
    dec = TransformerDecoder(2, D, H, FF, 0.0, cross_attention=True).eval()
    src, tgt = _padded_batch([10, 7, 4], S), _padded_batch([8, 6, 5], T)
    src_mask = padding_mask(src, PAD)
    mem = enc(emb_s(src), src_mask)
    out = dec(emb_t(tgt), decoder_self_mask(tgt, PAD), mem, src_mask)
    assert mem.shape == (B, S, D) and out.shape == (B, T, D)
    src_g = src.clone()
    src_g[src == PAD] = torch.randint(1, V, (int((src == PAD).sum()),))
    mem_g = enc(emb_s(src_g), src_mask)
    out_g = dec(emb_t(tgt), decoder_self_mask(tgt, PAD), mem_g, src_mask)
    assert torch.allclose(out[:, :4], out_g[:, :4], atol=1e-5)   # real target positions unaffected


def test_tokenizer_roundtrip_and_padding():
    tok = SimpleTokenizer.build(["LoRA adapts large models.", "LoRA adapts models cheaply."], min_freq=1)
    ids = tok.encode("LoRA adapts models.", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids) == "lora adapts models ."
    assert tok.encode("unseenword")[0] == tok.unk_id
    assert len(tok.encode("a b c d e f g", max_len=4, add_bos=True, add_eos=True)) == 4
    batch = pad_batch([[2, 5, 3], [2, 6, 7, 8, 3]], pad_id=tok.pad_id)
    assert batch.shape == (2, 5) and batch[0, 3:].eq(tok.pad_id).all()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
    emb = TransformerEmbedding(V, D, 32, 0.0, PAD)
    enc = TransformerEncoder(2, D, H, FF, 0.0)
    print("\nShape trace (B=3, S=10, D=64, H=4, d_k=16):")
    ids = _padded_batch([10, 7, 4], S)
    x = emb(ids); print("  token ids            ", tuple(ids.shape))
    print("  embeddings + pos enc ", tuple(x.shape))
    print("  padding mask         ", tuple(padding_mask(ids, PAD).shape))
    print("  causal mask          ", tuple(causal_mask(S).shape))
    print("  encoder output       ", tuple(enc(x, padding_mask(ids, PAD)).shape))
