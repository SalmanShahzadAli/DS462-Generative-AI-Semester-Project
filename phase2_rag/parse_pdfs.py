"""Module 2a: parse the arXiv PDFs into clean, section-labelled paragraphs.

For every PDF in phase2_rag/corpus/pdfs/ this script
  1. extracts text lines with font size / boldness / position (PyMuPDF),
  2. removes running headers, footers, page numbers and the vertical arXiv watermark,
  3. restores reading order for two-column pages,
  4. detects section headings and maps them to canonical sections:
        Abstract | Introduction | Background | Method | Results | Discussion | Conclusion | Appendix
  5. drops front matter (title/authors) and the reference list,
  6. writes corpus/parsed/<paper_id>.json and a quality-control table (corpus/parsed/qc_report.csv).

The Abstract always comes from the clean arXiv metadata (papers.csv), not from the PDF.

Run from the repo root:
    python -m phase2_rag.parse_pdfs                  # all papers
    python -m phase2_rag.parse_pdfs --only LoRA      # one paper (shows its section outline)
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF (new import name)
except ImportError:
    import fitz
import pandas as pd

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
PDF_DIR, PARSED_DIR = CORPUS / "pdfs", CORPUS / "parsed"
OVERRIDES_PATH = ROOT / "section_overrides.json"
# Optional manual section labels for papers whose headings are non-standard, e.g.
#   {"Adapters": [["2 Adapter tuning", "Method"], ["3 Experiments", "Results"]]}
# A detected heading that contains the given text (case-insensitive) is forced to that section;
# the label "Skip" drops the text under that heading.


def load_overrides():
    return json.loads(OVERRIDES_PATH.read_text(encoding="utf-8")) if OVERRIDES_PATH.exists() else {}

SECTIONS = ["Abstract", "Introduction", "Background", "Method", "Results", "Discussion", "Conclusion", "Appendix"]

# Ordered rules: the first pattern that matches a top-level heading decides its canonical section.
HEADING_RULES = [
    ("Abstract", r"^abstract\b"),
    ("References", r"^(references|bibliography)\b"),
    ("Acknowledgments", r"^acknowledg"),
    ("Appendix", r"^(appendix|appendices|supplementary)"),
    ("Introduction", r"^(introduction|overview|motivation)\b"),
    ("Background", r"(related work|background|prior work|previous work|preliminar|literature)"),
    ("Discussion", r"(discussion|limitation|broader impact|ethic|societal)"),
    ("Conclusion", r"(conclusion|concluding|future work|summary)"),
    ("Results", r"(experiment|result|evaluation|empirical|analysis|ablation|benchmark|findings|performance|comparison|study)"),
    ("Method", r"(method|approach|model|architecture|framework|algorithm|design|technique|training|implementation|"
               r"system|proposed|formulation|our |setup)"),
]
UNNUMBERED = re.compile(
    r"^(abstract|introduction|related work|background|references|bibliography|acknowledg(?:e)?ments?|"
    r"conclusions?|discussion|appendix|limitations)\s*[:.]?$", re.I)
NUMBERED = re.compile(r"^((?:\d{1,2}|[IVX]{1,4})(?:\.\d{1,2}){0,3})\.?\s+([A-Za-z].{1,85})$")
LETTERED = re.compile(r"^([A-Z](?:\.\d{1,2}){0,2})\.?\s+([A-Za-z].{1,85})$")   # appendix: "A Extra results"
BOLD_HINTS = ("bold", "black", "medi", "cmbx", "-bd", "heavy", "semibold")


# ------------------------------------------------------------------ low-level extraction
def is_bold(span):
    return bool(span["flags"] & 16) or any(h in span["font"].lower() for h in BOLD_HINTS)


def join_spans(spans):
    """Concatenate spans; insert a space where the horizontal gap shows a missing one ("1" + "INTRODUCTION")."""
    out, prev_x1 = "", None
    for sp in spans:
        t = sp["text"]
        if prev_x1 is not None and sp["bbox"][0] - prev_x1 > 0.2 * sp["size"] \
                and not out.endswith(" ") and not t.startswith(" "):
            out += " "
        out += t
        prev_x1 = sp["bbox"][2]
    return out.strip()


def extract_page(page):
    """-> list of blocks: {bbox, lines: [{text, size, bold, bbox}]}; vertical text (watermarks) is skipped."""
    blocks = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        lines = []
        for ln in b["lines"]:
            dx, dy = ln["dir"]
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if abs(dx) < 0.9 or not spans:                       # rotated text or empty
                continue
            chars = sum(len(s["text"]) for s in spans)
            lines.append({
                "text": join_spans(spans),
                "size": max(s["size"] for s in spans),
                "bold": sum(len(s["text"]) for s in spans if is_bold(s)) > 0.6 * chars,
                "bbox": ln["bbox"],
            })
        if lines:
            blocks.append({"bbox": b["bbox"], "lines": lines})
    return blocks


def body_font_size(pages_blocks):
    """Most common font size by character count = body text size."""
    counts = Counter()
    for blocks in pages_blocks:
        for b in blocks:
            for ln in b["lines"]:
                counts[round(ln["size"] * 2) / 2] += len(ln["text"])      # 0.5 pt bins: 10.8/10.9/11.0 -> 11.0
    return counts.most_common(1)[0][0] if counts else 10.0


NUM_ONLY = re.compile(r"^\d{1,2}(?:\.\d{1,2}){0,3}\.?$")


def merge_number_lines(blocks, body):
    """LaTeX often emits the section number and its title as separate lines ("3" ... "Model Architecture").
    Re-join a bold/large number-only line with the line on the same baseline to its right."""
    flat = [(bi, li, ln) for bi, b in enumerate(blocks) for li, ln in enumerate(b["lines"])]
    drop = set()
    for bi, li, ln in flat:
        if not NUM_ONLY.match(ln["text"]) or not (ln["bold"] or ln["size"] >= body + 0.6):
            continue
        for bj, lj, other in flat:
            if (bj, lj) == (bi, li) or (bj, lj) in drop:
                continue
            gap = other["bbox"][0] - ln["bbox"][2]
            if abs(other["bbox"][1] - ln["bbox"][1]) <= 3 and 0 <= gap <= 80 and other["text"][:1].isalpha():
                other["text"] = f'{ln["text"].rstrip(".")} {other["text"]}'
                other["bold"] = other["bold"] or ln["bold"]
                other["size"] = max(other["size"], ln["size"])
                drop.add((bi, li))
                break
    if not drop:
        return blocks
    out = []
    for bi, b in enumerate(blocks):
        lines = [ln for li, ln in enumerate(b["lines"]) if (bi, li) not in drop]
        if lines:
            out.append({"bbox": b["bbox"], "lines": lines})
    return out


def strip_running_text(pages_blocks, page_heights):
    """Remove page numbers and headers/footers that repeat across pages (top/bottom 7% of the page)."""
    zone_keys = Counter()
    for blocks, H in zip(pages_blocks, page_heights):
        seen = set()
        for b in blocks:
            for ln in b["lines"]:
                y0, y1 = ln["bbox"][1], ln["bbox"][3]
                if y0 < 0.07 * H or y1 > 0.93 * H:
                    seen.add(re.sub(r"\d+", "#", ln["text"].lower()))
        zone_keys.update(seen)
    repeated = {k for k, c in zone_keys.items() if c >= max(3, 0.3 * len(pages_blocks))}
    out = []
    for blocks, H in zip(pages_blocks, page_heights):
        kept = []
        for b in blocks:
            lines = []
            for ln in b["lines"]:
                in_zone = ln["bbox"][1] < 0.07 * H or ln["bbox"][3] > 0.93 * H
                key = re.sub(r"\d+", "#", ln["text"].lower())
                if in_zone and (key in repeated or re.fullmatch(r"[\d\s]+", ln["text"])):
                    continue
                lines.append(ln)
            if lines:
                kept.append({"bbox": b["bbox"], "lines": lines})
        out.append(kept)
    return out


def reading_order(blocks, page_w):
    """Order blocks top-to-bottom; on two-column pages emit the left column before the right one."""
    if not blocks:
        return blocks
    mid = page_w / 2

    def side(b):
        x0, _, x1, _ = b["bbox"]
        if x0 < mid - 8 and x1 > mid + 8:
            return "full"
        return "left" if (x0 + x1) / 2 < mid else "right"

    nchars = lambda b: sum(len(l["text"]) for l in b["lines"])
    weight = Counter()
    for b in blocks:
        weight[side(b)] += nchars(b)
    total = sum(weight.values()) or 1
    if min(weight["left"], weight["right"]) < 0.2 * total:       # single-column page
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    ordered, band = [], []

    def flush():
        ordered.extend(sorted([b for b in band if side(b) == "left"], key=lambda b: b["bbox"][1]))
        ordered.extend(sorted([b for b in band if side(b) == "right"], key=lambda b: b["bbox"][1]))
        band.clear()

    for b in sorted(blocks, key=lambda b: b["bbox"][1]):
        if side(b) == "full":
            flush()
            ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


# ------------------------------------------------------------------ headings
# Section numbers: "3", "3.1", "3.1.2." or Roman "IV." / "IV " (Roman numerals need a separator so that
# "INTRODUCTION" is not read as "I" + "NTRODUCTION"); digits may touch the title ("2RELATED WORKS").
NUM_PREFIX = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,4}[.\s])\s*(?=[A-Za-z(])(.*)$")


def heading_level(number):
    """"3" -> 1, "3.1" -> 2, "3.1.2." -> 3, "IV." -> 1"""
    n = number.strip().rstrip(".")
    return n.count(".") + 1 if n[:1].isdigit() else 1


def map_heading(text):
    t = text.strip()
    m = NUM_PREFIX.match(t)
    t = m.group(2) if m else re.sub(r"^[A-Z](?:\.\d{1,2})*\.?\s+", "", t)    # "3 Method" / "A Extra results"
    t = t.lower()
    best = None                                   # (position in heading, rule order, name): earliest keyword wins,
    for order, (name, pattern) in enumerate(HEADING_RULES):   # so "Results and Discussion" -> Results
        m = re.search(pattern, t)
        if m and (best is None or (m.start(), order) < best[:2]):
            best = (m.start(), order, name)
    return best[2] if best else None


def title_ok(title):
    """A real heading title is mostly letters (rejects table rows such as "4.7M 91.9+-.2" or "3E-04")."""
    letters = sum(c.isalpha() for c in title)
    return letters >= 4 and letters / max(1, len(title)) >= 0.6


def parse_heading(line, body_size, allow_letters):
    """Return (level, text) if the line looks like a section heading, else None.
    A heading is a short, bold / larger / ALL-CAPS line that is either numbered ("3", "3.1", "IV")
    or an unnumbered line whose words map to a known section ("CONCLUSION AND FUTURE WORK")."""
    text = line["text"].strip()
    if not 3 <= len(text) <= 95:
        return None
    emphasised = line["bold"] or line["size"] >= body_size + 0.6 or (text.isupper() and len(text) > 4)
    if not emphasised:
        return None
    words = text.split()
    if text.endswith(".") and len(words) > 6:                      # a sentence, not a heading
        return None
    m = NUM_PREFIX.match(text)
    if m:
        title = m.group(2).strip()
        if title_ok(title) and (title[0].isupper() or title[0] == "("):
            return heading_level(m.group(1)), text
    if allow_letters:
        m = LETTERED.match(text)
        if m and title_ok(m.group(2)):
            return m.group(1).count(".") + 1, text
    bare = text.rstrip(".: ")
    if bare != text and map_heading(bare) != "Abstract":          # "Practical Benefits and Limitations." = run-in
        return None
    strong = line["bold"] or text.isupper() or line["size"] >= body_size + 1.5
    if strong and len(words) <= 8 and text[0].isupper() and map_heading(text) is not None:
        return 1, text
    return None


def join_lines(lines):
    """Join the lines of a paragraph, repairing hyphenation at line ends."""
    out = ""
    for ln in lines:
        t = ln.strip()
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t
        else:
            out = f"{out} {t}" if out else t
    return re.sub(r"\s+", " ", out).strip()


YEAR = re.compile(r"\b(19|20)\d{2}[a-z]?\b")
REF_WORDS = re.compile(r"\b(doi|arxiv|proceedings|proc\.|journal of|pp\.|vol\.|url|preprint|conference on|"
                       r"transactions on)\b", re.I)


def looks_like_reference(text):
    """Bibliography entry: short, several commas, a year and a venue/identifier word."""
    return len(text) < 800 and text.count(",") >= 3 and bool(YEAR.search(text)) and bool(REF_WORDS.search(text))


def looks_like_text(s):
    letters = sum(c.isalpha() for c in s)
    return len(s) >= 40 and letters / max(1, len(s)) >= 0.6      # drops table cells, axis labels, equations


# ------------------------------------------------------------------ one paper
def parse_pdf(pdf_path, overrides=()):
    doc = fitz.open(pdf_path)
    pages_blocks = [extract_page(p) for p in doc]
    heights = [p.rect.height for p in doc]
    widths = [p.rect.width for p in doc]
    body = body_font_size(pages_blocks)
    pages_blocks = [merge_number_lines(b, body) for b in pages_blocks]
    pages_blocks = strip_running_text(pages_blocks, heights)

    paragraphs = []
    mode, canon, heading = "front", None, ""          # front -> abstract -> body -> refs
    seen_refs, ref_run, events, seen_method = False, 0, [], False
    for pno, (blocks, W) in enumerate(zip(pages_blocks, widths), start=1):
        for block in reading_order(blocks, W):
            buf = []

            def flush():
                nonlocal buf, ref_run, mode, seen_refs
                if buf and mode == "body" and canon:
                    text = join_lines(buf)
                    if looks_like_reference(text):
                        ref_run += 1
                        if ref_run >= 3 and mode == "body":               # a bibliography without a heading
                            mode, seen_refs = "refs", True
                            events.append(f"bibliography detected by pattern on p{pno}")
                    elif looks_like_text(text):
                        ref_run = 0
                        paragraphs.append({"section": canon, "heading": heading, "page": pno, "text": text})
                buf = []

            for ln in block["lines"]:
                h = parse_heading(ln, body, allow_letters=seen_refs)
                if h is None:
                    buf.append(ln["text"])
                    continue
                flush()
                level, text = h
                forced = next((sec for pat, sec in overrides if pat.lower() in text.lower()), None)
                if forced:                                                # manual override from section_overrides.json
                    mode, canon = ("skip", canon) if forced == "Skip" else ("body", forced)
                    heading = text
                    continue
                if level == 1:
                    name = map_heading(text)
                    if name == "References":
                        if mode == "body":                                # ignore a stray heading in the front matter
                            mode, seen_refs = "refs", True
                            events.append(f"References heading on p{pno}")
                    elif seen_refs:                                       # everything after the references is appendix
                        mode, canon = "body", "Appendix"
                    elif name == "Acknowledgments":
                        mode = "skip"                                     # thanks/funding text is not content
                    elif name == "Abstract":
                        mode = "abstract"
                    elif name in SECTIONS and (mode == "body" or name == "Introduction" or NUM_PREFIX.match(text)):
                        mode, canon = "body", name
                        seen_method = seen_method or name == "Method"
                    elif mode == "abstract" and NUM_PREFIX.match(text):   # first numbered heading after the abstract
                        mode, canon = "body", "Introduction"
                    elif (name is None and mode == "body" and canon in ("Introduction", "Background")
                          and not seen_method and NUM_PREFIX.match(text)):
                        canon, seen_method = "Method", True                  # e.g. "3 QLoRA Finetuning", "2 Adapter tuning"
                    # otherwise: unrecognised top-level heading keeps the current section
                heading = text
            flush()
    return {"pages": len(doc), "paragraphs": paragraphs, "events": events}


def process(paper_id, meta_row):
    parsed = parse_pdf(PDF_DIR / f"{paper_id}.pdf", load_overrides().get(paper_id, []))
    abstract = {"section": "Abstract", "heading": "Abstract", "page": 1, "text": meta_row["abstract"]}
    record = {"paper_id": paper_id, "arxiv_id": meta_row["arxiv_id"], "title": meta_row["title"],
              "year": int(meta_row["year"]), "pages": parsed["pages"],
              "events": parsed["events"], "paragraphs": [abstract] + parsed["paragraphs"]}
    (PARSED_DIR / f"{paper_id}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


def qc_row(record):
    chars = defaultdict(int)
    for p in record["paragraphs"]:
        chars[p["section"]] += len(p["text"])
    row = {"paper_id": record["paper_id"], "pages": record["pages"], "paragraphs": len(record["paragraphs"]),
           "chars": sum(chars.values())}
    row.update({s: chars[s] for s in SECTIONS})
    missing = [s for s in ("Introduction", "Method", "Results") if chars[s] == 0]
    flags = (["missing: " + ",".join(missing)] if missing else []) + (
        ["very short body"] if sum(chars.values()) - chars["Abstract"] < 8000 else [])
    row["flags"] = " | ".join(flags)
    return row


def print_outline(record):
    print(f"\nOutline of {record['paper_id']} ({record['pages']} pages)  events: {record.get('events')}")
    last = None
    for p in record["paragraphs"]:
        key = (p["section"], p["heading"])
        if key != last:
            print(f"  [{p['section']:12s}] p{p['page']:<3d} {p['heading'][:70]}")
            last = key


def dump_lines(paper_id, pages):
    """Print size / bold / position of every line (and whether it is read as a heading)."""
    doc = fitz.open(PDF_DIR / f"{paper_id}.pdf")
    pb = [extract_page(p) for p in doc]
    body = body_font_size(pb)
    pb = [merge_number_lines(b, body) for b in pb]
    print(f"{paper_id}: body font size {body}")
    for pno in pages:
        for b in reading_order(pb[pno - 1], doc[pno - 1].rect.width):
            for ln in b["lines"]:
                h = parse_heading(ln, body, True)
                print(f"p{pno} size {ln['size']:5.1f} {'B' if ln['bold'] else ' '} x{ln['bbox'][0]:4.0f} y{ln['bbox'][1]:4.0f} "
                      f"{'<<HEADING' if h else '         '} | {ln['text'][:90]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="parse a single paper_id and print its outline")
    ap.add_argument("--dump", help="paper_id: print line features (size, bold, position) for debugging")
    ap.add_argument("--pages", nargs="+", type=int, default=[1, 2], help="pages for --dump")
    args = ap.parse_args()
    if args.dump:
        return dump_lines(args.dump, args.pages)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(CORPUS / "papers.csv", dtype=str).set_index("paper_id")   # str keeps ids like 2101.00190
    ids = [args.only] if args.only else list(meta.index)
    rows = []
    for pid in ids:
        try:
            rec = process(pid, meta.loc[pid].to_dict())
        except Exception as e:
            print(f"{pid:15s} FAILED: {e}")
            rows.append({"paper_id": pid, "flags": f"FAILED: {e}"})
            continue
        rows.append(qc_row(rec))
        if args.only:
            print_outline(rec)
    qc = pd.DataFrame(rows).fillna(0)
    if not args.only:
        qc.to_csv(PARSED_DIR / "qc_report.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 100)
    print("\n" + qc.to_string(index=False))
    bad = qc[qc["flags"].astype(str).str.len() > 0]
    print(f"\n{len(qc) - len(bad)}/{len(qc)} papers parsed without flags; {len(bad)} to review.")


if __name__ == "__main__":
    main()
