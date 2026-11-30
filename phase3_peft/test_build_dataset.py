"""Tests for the dataset builder with the toy retriever.   python -m phase3_peft.test_build_dataset"""
import random

from phase2_rag.benchmark import MANUAL_TEMPLATE, norm
from phase2_rag.test_retriever import META, make
from phase3_peft.build_dataset import (OOS_QUESTIONS, assemble_answerable, assemble_hard_negative, drop_ids, grounded_fraction,
                                       make_example, oos_pool, passes_filters, repair_file, split_examples, split_sentences_safe,
                                       to_cited_answer, augment_unnamed, unname_question)

CHUNK = META[0]        # LoRA_Method_0


def test_to_cited_answer_puts_the_citation_before_the_period():
    out = to_cited_answer("LoRA adds low-rank matrices. It keeps the weights frozen!", "[LoRA, Method]")
    assert out == "LoRA adds low-rank matrices [LoRA, Method]. It keeps the weights frozen [LoRA, Method]."
    assert to_cited_answer("Is it cheap? Yes [Fake, Intro].", "[LoRA, Method]") == "Is it cheap [LoRA, Method]. Yes [LoRA, Method]."
    assert to_cited_answer("One. Two. Three. Four.", "[X, Y]").count("[X, Y]") == 3            # at most 3 sentences


def test_abbreviations_do_not_split_sentences():
    out = to_cited_answer("SBERT outperforms the BiLSTM approach of Dor et al. as shown in Table 4. It is also faster.", "[SBERT, Method]")
    assert out == "SBERT outperforms the BiLSTM approach of Dor et al. as shown in Table 4 [SBERT, Method]. It is also faster [SBERT, Method]."
    assert split_sentences_safe("See Fig. 3 for details, e.g. the first row. Next we compare.") == ["See Fig. 3 for details, e.g. the first row.", "Next we compare."]


def test_repair_fixes_formatting_and_drops_bad_answers():
    import json, tempfile
    from pathlib import Path
    chunks = [{"chunk_id": "LoRA_Method_0", "text": CHUNK["text"]}]
    base = {"prompt": [], "type": "answerable", "paper_id": "LoRA", "section": "Method", "chunk_id": "LoRA_Method_0"}
    rows = [{**base, "id": "a1", "completion": [{"role": "assistant", "content": "LoRA injects trainable rank decomposition matrices et al [LoRA, Method]. into attention weights [LoRA, Method]."}]},
            {**base, "id": "a2", "completion": [{"role": "assistant", "content": "The passage says LoRA freezes the pretrained weights [LoRA, Method]."}]},
            {**base, "id": "a3", "completion": [{"role": "assistant", "content": "Bananas are delicious yellow tropical fruits eaten daily [LoRA, Method]."}]},
            {"id": "o1", "type": "oos", "prompt": [], "completion": [{"role": "assistant", "content": "Insufficient evidence"}]}]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "train.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        kept = repair_file(path, chunks)
        assert [r["id"] for r in kept] == ["a1", "o1"]                       # 'the passage' and ungrounded answers dropped
        assert kept[0]["completion"][0]["content"].count("[LoRA, Method]") == 1 and kept[1]["completion"][0]["content"] == "Insufficient evidence"
        assert (Path(d) / "train.jsonl.bak").exists()
        drop_ids(path, ["o1"])
        assert [json.loads(l)["id"] for l in open(path)] == ["a1"]


def test_unname_question():
    assert unname_question("In the LoRA paper, how many parameters were trained?") == "How many parameters were trained?"
    assert unname_question("In the Self-RAG paper, what is a reflection token?") == "What is a reflection token?"
    assert unname_question("What does LoRA freeze?") is None


def test_augment_keeps_only_variants_the_retriever_finds_by_itself():
    r = make()
    by_id = {m["chunk_id"]: m for m in META}
    ex = [{"id": "a1", "type": "answerable", "question": "In the LoRA paper, what do low rank adaptation matrices inject into attention weights?",
           "completion": [{"role": "assistant", "content": "They inject trainable matrices [LoRA, Method]."}], "paper_id": "LoRA",
           "section": "Method", "chunk_id": "LoRA_Method_0"}]
    out = augment_unnamed(ex, r, by_id, random.Random(0), k=3)
    assert len(out) == 1 and out[0]["unnamed"] is True and out[0]["question"].startswith("What do low rank")
    assert out[0]["completion"][0]["content"] == ex[0]["completion"][0]["content"] and "LoRA_Method_0" in out[0]["context_ids"]
    far = [{**ex[0], "question": "In the LoRA paper, why do bananas ripen quickly in warm weather?",
            "chunk_id": "RAG_Discussion_0", "paper_id": "RAG", "section": "Discussion"}]       # gold is the LAST chunk: zero-score ties favour chunk 0
    assert augment_unnamed(far, r, by_id, random.Random(0), k=1) == []                    # not retrievable -> dropped


def test_filters_reject_bad_drafts():
    ok_q, ok_a = "In the LoRA paper, what do the injected matrices do?", "They inject trainable rank decomposition matrices into attention weights."
    assert passes_filters(ok_q, ok_a, CHUNK)
    assert not passes_filters("What does the passage say about LoRA matrices?", ok_a, CHUNK)       # mentions 'the passage'
    assert not passes_filters(ok_q, "Bananas are delicious yellow tropical fruits eaten daily.", CHUNK)   # not grounded
    assert not passes_filters("What is LoRA", ok_a, CHUNK)                                           # not a question
    assert grounded_fraction(ok_a, CHUNK["text"]) > 0.6


def test_answerable_context_always_contains_the_source_chunk():
    r = make()
    hits, forced = assemble_answerable(r, "retrieval augmented generation memory", CHUNK, random.Random(0), k=2)
    assert forced and len(hits) == 2 and CHUNK["chunk_id"] in [h["chunk_id"] for h in hits]
    hits, forced = assemble_answerable(r, "low rank adaptation attention weights matrices", CHUNK, random.Random(0), k=3)
    assert not forced and CHUNK["chunk_id"] in [h["chunk_id"] for h in hits]


def test_hard_negative_context_has_no_chunk_of_the_gold_paper():
    hits = assemble_hard_negative(make(), "In the LoRA paper, what rank was used?", "LoRA", k=5)
    assert hits and all(h["paper_id"] != "LoRA" for h in hits)


def test_example_matches_the_inference_prompt():
    r = make()
    hits = r.search("low rank adaptation", k=3)
    ex = make_example("a001", "answerable", "What is LoRA?", hits, "LoRA adapts weights [LoRA, Method].", paper_id="LoRA")
    assert ex["prompt"][0]["role"] == "system" and ex["prompt"][1]["role"] == "user" and ex["completion"][0]["role"] == "assistant"
    assert all(h["cite"] in ex["prompt"][1]["content"] for h in hits) and "Question: What is LoRA?" in ex["prompt"][1]["content"]
    assert ex["context_ids"] == [h["chunk_id"] for h in hits]


def test_stratified_split_keeps_the_mix():
    ex = [{"id": f"a{i}", "type": "answerable"} for i in range(60)] + [{"id": f"h{i}", "type": "hard_negative"} for i in range(20)] \
       + [{"id": f"o{i}", "type": "oos"} for i in range(10)]
    train, val = split_examples(ex, 18)
    assert len(val) == 18 and len(train) == 72 and {e["id"] for e in train}.isdisjoint({e["id"] for e in val})
    assert {e["type"] for e in val} == {"answerable", "hard_negative", "oos"}


def test_oos_questions_are_unique_and_do_not_leak_the_benchmark():
    assert len(OOS_QUESTIONS) == len({norm(q) for q in OOS_QUESTIONS}) and len(OOS_QUESTIONS) >= 60
    bench_oos = {norm(m["question"]) for m in MANUAL_TEMPLATE if m["type"] == "oos"}
    assert not (bench_oos & {norm(q) for q in oos_pool(set())})


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
