import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Data lives on D: by default (C: is nearly full). Override with AMTRANS_DATA.
DATA = Path(os.environ.get("AMTRANS_DATA", r"D:\amtrans\data"))
RUNS = DATA.parent / "runs"
# NLLB (~2.5 GB) would otherwise download to C:\Users\...\.cache. Must be set before
# transformers is imported; every module imports this package first.
os.environ.setdefault("HF_HOME", str(DATA.parent / "hf"))


def read_tsv(path):
    """Rows of (relative image path, text, kind)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines("\t".join(r) + "\n" for r in rows)


def clean(text):
    """Collapse the double spaces and stray newlines in source labels."""
    return " ".join(text.split())
