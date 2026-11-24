"""Sanity tests for the chunker.   Run from the repo root:  python -m phase2_rag.test_chunking"""
from phase2_rag.chunking import chunk_paper, is_sentence_end, split_windows


def _sentences(prefix, n_sent, words_per_sent=12):
    return " ".join(" ".join(f"{prefix}{s}w{w}" for w in range(words_per_sent - 1)) + f" end{prefix}{s}."
                    for s in range(n_sent))


def _record():
    return {"paper_id": "Toy", "title": "A Toy Paper", "year": 2026, "paragraphs": [
        {"section": "Abstract", "heading": "Abstract", "page": 1, "text": _sentences("a", 12)},
        {"section": "Introduction", "heading": "1 Introduction", "page": 1, "text": _sentences("i", 20)},
        {"section": "Introduction", "heading": "1 Introduction", "page": 2, "text": _sentences("j", 20)},
        {"section": "Method", "heading": "3 Method", "page": 3, "text": _sentences("m", 5)},
        {"section": "Results", "heading": "4 Results", "page": 4, "text": "too short"},
    ]}


def test_sentence_end():
    assert is_sentence_end("models.") and is_sentence_end("work?")
    assert not is_sentence_end("al.") and not is_sentence_end("e.g.") and not is_sentence_end("3.")
    assert not is_sentence_end("model")


def test_ids_unique_and_sections_never_mixed():
    chunks = chunk_paper(_record(), size=100, overlap=20)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert {c["section"] for c in chunks} == {"Abstract", "Introduction", "Method"}      # "Results" fragment dropped
    assert sum(c["section"] == "Abstract" for c in chunks) == 1                           # abstract = one chunk
    intro = [c for c in chunks if c["section"] == "Introduction"]
    assert intro[0]["page"] == 1 and intro[-1]["page_end"] == 2 and all(c["cite"] == "[Toy, Introduction]" for c in intro)


def test_windows_overlap_cover_everything_and_snap_to_sentences():
    words = _sentences("x", 60).split()                         # 720 words
    wins = split_windows(words, size=100, overlap=20)
    assert wins[0][0] == 0 and wins[-1][1] == len(words)
    covered = set()
    for a, b in wins:
        covered.update(range(a, b))
        assert b - a <= 100 + 20                                # absorbed tail never makes a chunk much longer
    assert covered == set(range(len(words)))                    # no word is lost
    for (a1, b1), (a2, b2) in zip(wins, wins[1:]):
        assert 0 < b1 - a2 <= 20                                # consecutive chunks overlap by at most `overlap`
        assert is_sentence_end(words[a2 - 1])                   # next chunk starts at a sentence start
        assert is_sentence_end(words[b1 - 1])                   # and each chunk ends at a sentence end


def test_ligatures_are_normalised():
    rec = {"paper_id": "L", "title": "t", "year": 2026, "paragraphs": [
        {"section": "Method", "heading": "3 Method", "page": 1,
         "text": "We \ufb01ne-tune and e\ufb03ciently adapt the \ufb02at model parameters for every downstream task we study here."}]}
    text = chunk_paper(rec, size=100, overlap=20)[0]["text"]
    assert "fine-tune" in text and "efficiently" in text and "flat" in text and "\ufb01" not in text


def test_small_section_is_single_chunk():
    chunks = [c for c in chunk_paper(_record(), size=100, overlap=20) if c["section"] == "Method"]
    assert len(chunks) == 1 and chunks[0]["n_words"] == 60


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
    rec = chunk_paper(_record(), size=100, overlap=20)
    print("\nExample chunks (toy paper, size 100, overlap 20):")
    for c in rec:
        print(f"  {c['chunk_id']:16s} pages {c['page']}-{c['page_end']} words {c['n_words']:3d}  {c['cite']}")
