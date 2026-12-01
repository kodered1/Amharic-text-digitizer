"""Pull a chosen subset of Fidel line images out of its remote zips with HTTP range
requests, so the 13.5 GB of zips never get downloaded whole.

Leakage rule: Fidel's own train/test split shares documents (typed_3777 is in test,
hand_3777 in train, same text). So we pool both label files and re-split:
documents (the number in typed_3642_line_6.png) go 80/20, handwriting writers go 80/20,
and a handwritten line is kept only if its document AND writer land on the same side.

Also writes text_train.txt: every line of text from train-side documents, used by
synth_lines.py as its text source.
"""
import argparse
import csv
import random
import re
import time
import urllib.request
from collections import Counter

from remotezip import RemoteZip

from amtrans import DATA, clean, write_tsv

BASE = "https://huggingface.co/datasets/upanzi/fidel-dataset/resolve/main/"
OUT = DATA / "fidel"


def retry(fn, what, tries=5):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors come in many types here
            if attempt == tries - 1:
                raise
            print(f"  retry {what}: {e}")
            time.sleep(5 * (attempt + 1))


def labels(name):
    path = OUT / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        retry(lambda: urllib.request.urlretrieve(BASE + name, tmp), name)
        tmp.replace(path)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--typed", type=int, nargs=2, default=[1200, 300], metavar=("TRAIN", "TEST"))
    ap.add_argument("--hand", type=int, nargs=2, default=[400, 100], metavar=("TRAIN", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    rows = [dict(r, zip="train-clean.zip") for r in labels("train_labels.csv")]
    rows += [dict(r, zip="test-clean.zip") for r in labels("test_labels.csv")]
    for r in rows:
        r["text"] = clean(r["line_text"])
        m = re.search(r"(\d+)_line_", r["image_filename"])
        r["doc"] = m.group(1) if m else r["image_filename"]
    rows = [r for r in rows if r["text"]]
    print("Fidel lines by type:", Counter(r["type"] for r in rows))

    def side(keys):  # stable 80/20 assignment of ids to train/test
        keys = sorted(set(keys))
        rng.shuffle(keys)
        return set(keys[: len(keys) // 5])

    test_docs = side(r["doc"] for r in rows)
    test_writers = side(r["writer"] for r in rows if r["type"] == "handwritten")

    def split_of(r):
        s = "test" if r["doc"] in test_docs else "train"
        if r["type"] == "handwritten" and (r["writer"] in test_writers) != (s == "test"):
            return None  # document and writer disagree: drop to avoid leakage
        return s

    pools = {}
    for r in rows:
        pools.setdefault((r["type"], split_of(r)), []).append(r)

    with open(OUT / "text_train.txt", "w", encoding="utf-8") as f:
        f.writelines(r["text"] + "\n" for r in rows if r["doc"] not in test_docs)

    wanted = []
    for kind, (n_train, n_test) in [("typed", args.typed), ("handwritten", args.hand)]:
        for split, n in [("train", n_train), ("test", n_test)]:
            pool = pools.get((kind, split), [])
            if len(pool) < n:
                raise SystemExit(f"only {len(pool)} {kind}/{split} lines, wanted {n}")
            wanted += [(split, r) for r in rng.sample(pool, n)]

    for zname in ("train-clean.zip", "test-clean.zip"):
        todo = [(s, r) for s, r in wanted if r["zip"] == zname]
        if not todo:
            continue
        print(f"reading index of {zname} ...")
        with retry(lambda: RemoteZip(BASE + zname), zname) as zf:
            by_name = {n.rsplit("/", 1)[-1]: n for n in zf.namelist() if "__MACOSX" not in n}
            for i, (split, r) in enumerate(todo, 1):
                dest = OUT / split / r["image_filename"]
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = retry(lambda: zf.read(by_name[r["image_filename"]]), r["image_filename"])
                dest.write_bytes(data)
                if i % 100 == 0:
                    print(f"  {zname}: {i}/{len(todo)}")

    kind_name = {"typed": "typed", "handwritten": "hand"}
    for split in ("train", "test"):
        write_tsv(OUT / f"labels_{split}.tsv", [
            (f"fidel/{split}/{r['image_filename']}", r["text"], kind_name[r["type"]])
            for s, r in wanted if s == split])
    print("done:", Counter((s, r["type"]) for s, r in wanted))


if __name__ == "__main__":
    main()
