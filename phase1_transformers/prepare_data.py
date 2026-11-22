"""Module 1b data: build the arXiv-abstract dataset for the Phase 1 models.

Classes (Track 1 toy task): NLP = cs.CL, CV = cs.CV, ML = cs.LG (primary category only,
so each paper has exactly one label). Abstracts are sampled across 2019-2025, four
quarters per year, to avoid a single-month or LLM-only bias.

Run from the repo root:   python -m phase1_transformers.prepare_data
Outputs (phase1_transformers/data/):
    abstracts.csv    arxiv_id, label, year, title, abstract, split (train/val/test = 80/10/10, stratified)
    tokenizer.json   word-level vocabulary built from the TRAIN split only
"""
import csv
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from phase1_transformers.tokenizer import SimpleTokenizer, basic_tokenize

DATA = Path(__file__).resolve().parent / "data"
CATS = {"cs.CL": "NLP", "cs.CV": "CV", "cs.LG": "ML"}
YEARS = range(2019, 2026)
QUARTERS = [("0101", "0331"), ("0401", "0630"), ("0701", "0930"), ("1001", "1231")]
PER_CLASS_QUARTER = 54        # 7 years x 4 quarters x 54 = about 1500 per class
FETCH = 150                   # results requested per (class, quarter); some are cross-lists and are dropped
MIN_WORDS = 40
SEED = 42

ATOM, ARXIV = "{http://www.w3.org/2005/Atom}", "{http://arxiv.org/schemas/atom}"
API = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "DS462-student-project (academic use)"}


def clean(t):
    return re.sub(r"\s+", " ", t or "").strip()


def fetch_window(cat, year, q_start, q_end):
    query = f"cat:{cat} AND submittedDate:[{year}{q_start}0000 TO {year}{q_end}2359]"
    params = {"search_query": query, "start": 0, "max_results": FETCH,
              "sortBy": "submittedDate", "sortOrder": "descending"}
    for attempt in range(3):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=120)
            r.raise_for_status()
            return ET.fromstring(r.text)
        except Exception as e:
            print(f"   retry {attempt + 1}/3 after error: {e}")
            time.sleep(8)
    return None


def collect():
    rows, seen = [], set()
    for cat, label in CATS.items():
        for year in YEARS:
            for q_start, q_end in QUARTERS:
                root = fetch_window(cat, year, q_start, q_end)
                time.sleep(3)                                    # arXiv asks for >= 3 s between calls
                kept = 0
                if root is not None:
                    for e in root.findall(ATOM + "entry"):
                        prim = e.find(ARXIV + "primary_category")
                        if prim is None or prim.get("term") != cat:   # drop cross-listed papers
                            continue
                        aid = re.sub(r"v\d+$", "", e.findtext(ATOM + "id", "").rsplit("/abs/", 1)[-1])
                        abstract = clean(e.findtext(ATOM + "summary"))
                        if aid in seen or len(abstract.split()) < MIN_WORDS:
                            continue
                        seen.add(aid)
                        rows.append({"arxiv_id": aid, "label": label, "year": year,
                                     "title": clean(e.findtext(ATOM + "title")), "abstract": abstract})
                        kept += 1
                        if kept >= PER_CLASS_QUARTER:
                            break
                print(f"{cat} {year} {q_start}-{q_end}: kept {kept}")
    return rows


def add_splits(rows):
    rng = random.Random(SEED)
    for label in CATS.values():
        group = [r for r in rows if r["label"] == label]
        rng.shuffle(group)
        n_train, n_val = int(0.8 * len(group)), int(0.1 * len(group))
        for i, r in enumerate(group):
            r["split"] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return rows


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    csv_path = DATA / "abstracts.csv"
    if csv_path.exists() and "--refresh" not in sys.argv:
        sys.exit(f"{csv_path} already exists (use --refresh to download again).")
    rows = add_splits(collect())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arxiv_id", "label", "year", "title", "abstract", "split"])
        w.writeheader()
        w.writerows(rows)

    train_texts = [r["abstract"] for r in rows if r["split"] == "train"]
    tok = SimpleTokenizer.build(train_texts, max_size=8000, min_freq=2)
    tok.save(DATA / "tokenizer.json")

    print("\nCounts (label x split):")
    for label in CATS.values():
        counts = {s: sum(1 for r in rows if r["label"] == label and r["split"] == s) for s in ("train", "val", "test")}
        print(f"  {label:4s} {counts}")
    lens = [len(basic_tokenize(r["abstract"])) for r in rows]
    print(f"\nTotal {len(rows)} abstracts | vocab size {len(tok)} | mean length {sum(lens) / len(lens):.0f} tokens"
          f" | {100 * sum(l > 126 for l in lens) / len(lens):.0f}% longer than 128 (will be truncated)")


if __name__ == "__main__":
    main()
