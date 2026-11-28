"""Tests for the training-data plumbing with a fake tokenizer (no GPU / model download).
Run from the repo root:   python -m phase3_peft.test_train_qlora
"""
from phase3_peft.train_qlora import Collator, featurize, make_training_args, tokenize_example


class FakeTok:
    eos_token = "<eos>"
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


EX = {"prompt": [{"role": "system", "content": "rules"}, {"role": "user", "content": "Q?"}],
      "completion": [{"role": "assistant", "content": "A [P, S]."}]}


def test_prompt_is_masked_and_completion_is_trained():
    tok = FakeTok()
    f = tokenize_example(EX, tok)
    n_prompt = len(tok.apply_chat_template(EX["prompt"], add_generation_prompt=True))
    assert len(f["input_ids"]) == len(f["labels"]) and f["labels"][:n_prompt] == [-100] * n_prompt
    completion = f["labels"][n_prompt:]
    assert "".join(chr(c) for c in completion) == "A [P, S].<eos>"          # the stop token is trained too
    assert f["input_ids"][n_prompt:] == completion


def test_overlong_examples_are_skipped():
    assert tokenize_example(EX, FakeTok(), max_len=10) is None
    assert len(featurize([EX, EX], FakeTok(), max_len=10)) == 0 and len(featurize([EX, EX], FakeTok(), max_len=2000)) == 2


def test_training_args_adapt_to_the_installed_version():
    import dataclasses

    @dataclasses.dataclass
    class NewArgs:                      # a "new" version: eval_strategy exists, warmup_ratio / save_only_model do not
        eval_strategy: str = "no"
        warmup_steps: int = 0
        learning_rate: float = 1e-3

    @dataclasses.dataclass
    class OldArgs:                      # an "old" version: only evaluation_strategy exists
        evaluation_strategy: str = "no"
        learning_rate: float = 1e-3

    new = make_training_args(NewArgs, {"warmup_steps": 5, "learning_rate": 2e-4, "save_only_model": True, "warmup_ratio": 0.1})
    assert new.eval_strategy == "epoch" and new.warmup_steps == 5 and new.learning_rate == 2e-4
    old = make_training_args(OldArgs, {"learning_rate": 2e-4, "warmup_steps": 5})
    assert old.evaluation_strategy == "epoch" and old.learning_rate == 2e-4


def test_collator_pads_with_ignore_labels():
    try:
        import torch
    except Exception:                      # not installed, or a broken install
        print("      (torch unavailable here - skipped; it runs in Colab)")
        return
    a = {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}
    b = {"input_ids": [8, 9], "labels": [-100, 9]}
    batch = Collator(pad_id=0)([a, b])
    assert batch["input_ids"].shape == (2, 3) and batch["input_ids"][1].tolist() == [8, 9, 0]
    assert batch["labels"][1].tolist() == [-100, 9, -100] and batch["attention_mask"][1].tolist() == [1, 1, 0]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
