"""Test-set CER through the app's own line cutter (split_lines), per kind.

Compare with `train_ocr --eval`, which feeds the ready-cut line images straight to the
model: the gap is what the line cutter costs.

    python -m scripts.eval_pipeline
"""
from collections import defaultdict

from PIL import Image

from amtrans import DATA, RUNS, read_tsv
from amtrans.ocr import Reader, levenshtein
from amtrans.pipeline import split_lines

read = Reader(RUNS / "ocr_best.pt")
edits, chars, extra = defaultdict(int), defaultdict(int), defaultdict(int)
for path, ref, kind in read_tsv(DATA / "splits" / "test.tsv"):
    lines = split_lines(Image.open(DATA / path))
    hyp = " ".join(t for t in read(lines) if t.strip())
    for k in (kind, "all"):
        edits[k] += levenshtein(hyp, ref)
        chars[k] += len(ref)
        extra[k] += len(lines) != 1
print({k: f"{edits[k] / chars[k]:.2%}" for k in chars})
print("images not cut into exactly 1 line:", dict(extra))
