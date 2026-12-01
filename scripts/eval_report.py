"""Per-line OCR results on the test split, for the evaluation page.

Writes three JSON files ({rows, meta}) to runs/eval/:
  lines.json   one row per test line: model alone and through the app's line cutter
  subs.json    one row per character substitution (ref char -> read char)
  epochs.json  validation CER per training epoch, from runs/train.log

    python -m scripts.eval_report            # CPU, so it runs beside the app
    python -m scripts.eval_report --device cuda
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image

from amtrans import DATA, RUNS, read_tsv
from amtrans.ocr import Reader, levenshtein, load_line
from amtrans.pipeline import split_lines


def align(ref, hyp):
    """Edit operations turning ref into hyp: counts and the substituted pairs."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops, pairs = n, m, {"sub": 0, "ins": 0, "del": 0}, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops["sub"] += 1
                pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops["del"] += 1
            i -= 1
        else:
            ops["ins"] += 1
            j -= 1
    return ops, pairs


def family(s):
    """Ethiopic syllables -> their consonant (7-8 vowel forms share one block of 8)."""
    return "".join(chr(0xE000 + (ord(c) - 0x1200) // 8) if "ሀ" <= c <= "፿" else c for c in s)


def is_vowel_slip(a, b):
    """Same consonant, different vowel form (e.g. በ vs ቡ)."""
    return a != b and family(a) == family(b) and "ሀ" <= a <= "፿"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = RUNS / "eval"
    out.mkdir(exist_ok=True)

    read = Reader(RUNS / "ocr_best.pt", device=args.device)
    rows, subs = [], []
    for idx, (path, ref, kind) in enumerate(read_tsv(DATA / "splits" / "test.tsv")):
        img = Image.open(DATA / path)
        t0 = time.perf_counter()
        with torch.inference_mode():
            probs = read.model(load_line(img)[None].to(read.device))[0].softmax(-1)
        best, ids = probs.max(-1)
        hyp = read.charset.decode(ids.tolist())
        ms_model = (time.perf_counter() - t0) * 1000
        emitted = best[ids != 0]
        conf = float(emitted.mean()) if len(emitted) else 0.0

        t0 = time.perf_counter()
        cut = split_lines(img)
        p_hyp = " ".join(t for t in read(cut) if t.strip())
        ms_pipe = (time.perf_counter() - t0) * 1000

        edits = levenshtein(hyp, ref)
        ops, pairs = align(ref, hyp)
        assert sum(ops.values()) == edits, (ref, hyp)        # self-check: alignment matches distance
        rw, hw = ref.split(), hyp.split()
        rows.append({
            "id": idx, "kind": kind, "image": path, "ref": ref, "hyp": hyp,
            "ref_chars": len(ref), "edits": edits, **ops,
            "ref_words": len(rw), "word_edits": levenshtein(hw, rw),
            "family_edits": levenshtein(family(hyp), family(ref)),
            "exact": int(hyp == ref), "confidence": round(conf, 4),
            "ms_model": round(ms_model, 1),
            "pipe_hyp": p_hyp, "pipe_edits": levenshtein(p_hyp, ref), "pipe_lines": len(cut),
            "ms_pipeline": round(ms_pipe, 1),
        })
        subs += [{"line": idx, "kind": kind, "ref_char": a, "read_char": b, "vowel_slip": int(is_vowel_slip(a, b))}
                 for a, b in pairs]
        if idx % 50 == 0:
            print(idx, kind, f"{edits}/{len(ref)}")

    code = Path(__file__).read_text(encoding="utf-8")
    meta = [{"label": "eval_report.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Checkpoint", "value": "runs/ocr_best.pt"},
            {"label": "Input", "value": "data/splits/test.tsv"},
            {"label": "Device", "value": args.device}]

    epochs = [{"epoch": int(e), "loss": float(l), "val_cer": float(c) / 100, "seconds": int(s)}
              for e, l, c, s in re.findall(r"epoch (\d+): loss ([\d.]+)\s+val CER ([\d.]+)%\s+\((\d+)s\)",
                                           (RUNS / "train.log").read_text(encoding="utf-8", errors="replace"))]
    for name, data in (("lines", rows), ("subs", subs), ("epochs", epochs)):
        (out / f"{name}.json").write_text(json.dumps({"rows": data, "meta": meta}, ensure_ascii=False),
                                          encoding="utf-8")
    tot = sum(r["edits"] for r in rows) / sum(r["ref_chars"] for r in rows)
    print(f"wrote {out}: {len(rows)} lines, {len(subs)} substitutions, {len(epochs)} epochs, CER {tot:.2%}")


if __name__ == "__main__":
    main()
