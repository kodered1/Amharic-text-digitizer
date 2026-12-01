"""Test-set CER through the app's own line cutting, per kind.

Compare with `train_ocr --eval`, which feeds the ready-cut line images straight to the
model: the gap is what the cutting costs.

    python -m scripts.eval_pipeline                     # line follower only
    python -m scripts.eval_pipeline --layout            # layout.py text blocks first
    python -m scripts.eval_pipeline --layout --stamps   # ... and coloured-stamp removal
"""
import argparse
from collections import defaultdict

from PIL import Image

from amtrans import DATA, RUNS, read_tsv
from amtrans.ocr import Reader, levenshtein
from amtrans.pipeline import cut

ap = argparse.ArgumentParser()
ap.add_argument("--layout", action="store_true")
ap.add_argument("--stamps", action="store_true")
args = ap.parse_args()

read = Reader(RUNS / "ocr_best.pt")
edits, chars, extra = defaultdict(int), defaultdict(int), defaultdict(int)
for path, ref, kind in read_tsv(DATA / "splits" / "test.tsv"):
    lines = cut(Image.open(DATA / path), args.layout, args.stamps)
    hyp = " ".join(t for t in read(lines) if t.strip())
    for k in (kind, "all"):
        edits[k] += levenshtein(hyp, ref)
        chars[k] += len(ref)
        extra[k] += len(lines) != 1
print(vars(args), {k: f"{edits[k] / chars[k]:.2%}" for k in chars})
print("images not cut into exactly 1 line:", dict(extra))
