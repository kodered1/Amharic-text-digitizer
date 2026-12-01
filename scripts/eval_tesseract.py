"""Baseline: test-set CER of Tesseract, for comparison with our CRNN (eval_pipeline).

Needs Tesseract 5 with amh.traineddata (set TESSDATA_PREFIX if it is not in Tesseract's
own tessdata folder) and pytesseract.

    python -m scripts.eval_tesseract

Measured 2026-11-30 on the 500 test lines (CER: screen / typed / hand / all):
    layout.py pipeline (amh+eng)    37.3% / 11.9% / 91.0% / 27.9%
    plain Tesseract amh, --psm 7     5.0% /  7.4% / 86.7% / 19.4%
    ours (eval_pipeline)             0.2% /  3.4% / 24.0% /  6.2%
"""
from collections import defaultdict

import pytesseract
from PIL import Image

from amtrans import DATA, read_tsv
from amtrans.layout import extract_amharic_text
from amtrans.ocr import levenshtein

systems = {
    "layout.py pipeline (amh+eng)": lambda p: extract_amharic_text(p),
    "plain Tesseract amh, --psm 7": lambda p: pytesseract.image_to_string(Image.open(p), lang="amh",
                                                                          config="--oem 1 --psm 7"),
}
edits, chars = defaultdict(int), defaultdict(int)
for path, ref, kind in read_tsv(DATA / "splits" / "test.tsv"):
    for name, run in systems.items():
        hyp = " ".join(run(DATA / path).split())
        for k in (kind, "all"):
            edits[name, k] += levenshtein(hyp, ref)
            chars[name, k] += len(ref)
for name in systems:
    print(name, {k: f"{edits[n, k] / chars[n, k]:.2%}" for n, k in chars if n == name})
