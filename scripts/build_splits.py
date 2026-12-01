"""Merge every source's labels into splits/train.tsv and splits/test.tsv, and write
the OCR character set (from train text only).
"""
from collections import Counter

from amtrans import DATA, read_tsv, write_tsv


def main():
    out = {}
    for split in ("train", "test"):
        rows = []
        for f in sorted(DATA.glob(f"*/labels_{split}.tsv")):
            rows += read_tsv(f)
        missing = [r[0] for r in rows if not (DATA / r[0]).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} {split} images missing, e.g. {missing[0]}")
        write_tsv(DATA / "splits" / f"{split}.tsv", rows)
        out[split] = rows
        print(split, len(rows), dict(Counter(r[2] for r in rows)))

    chars = sorted(set("".join(r[1] for r in out["train"])))
    (DATA / "splits" / "charset.txt").write_text("".join(chars), encoding="utf-8")
    known = set(chars)
    unseen = Counter(c for r in out["test"] for c in r[1] if c not in known)
    print(f"charset: {len(chars)} chars; test chars never seen in train: {dict(unseen) or 'none'}")


if __name__ == "__main__":
    main()
