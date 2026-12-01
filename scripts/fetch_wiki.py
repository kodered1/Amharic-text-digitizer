"""Collect Amharic sentences from random Amharic Wikipedia articles.

Whole articles go to train or test (80/20), so no test sentence shares an article
with training text. Output: wiki/train.txt and wiki/test.txt, one sentence per line.
"""
import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request

from amtrans import DATA, clean

API = "https://am.wikipedia.org/w/api.php"
UA = {"User-Agent": "amtrans-ocr-research/0.1 (personal research script)"}
ETHIOPIC = re.compile(r"[ሀ-᎟]")


def random_articles(n=20):
    q = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "random", "grnnamespace": 0,
        "grnlimit": n, "prop": "extracts", "explaintext": 1, "exintro": 1, "exlimit": n})
    with urllib.request.urlopen(urllib.request.Request(f"{API}?{q}", headers=UA), timeout=30) as r:
        pages = json.load(r).get("query", {}).get("pages", {})
    return [p.get("extract", "") for p in pages.values()]


def sentences(article):
    for s in re.split(r"(?<=[።፧!?])", article):
        s = clean(s)
        letters = [c for c in s if c.isalpha()]
        # one screenshot line: mostly Ethiopic, not too short or long
        if 15 <= len(s) <= 90 and letters and sum(map(bool, map(ETHIOPIC.match, letters))) / len(letters) > 0.9:
            yield s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000, help="sentences wanted for train")
    ap.add_argument("--test", type=int, default=150)
    args = ap.parse_args()
    rng = random.Random(0)
    out = {"train": [], "test": []}
    seen = set()
    while len(out["train"]) < args.train or len(out["test"]) < args.test:
        try:
            articles = random_articles()
        except OSError as e:
            print("retry:", e)
            time.sleep(5)
            continue
        for a in articles:
            split = "test" if rng.random() < 0.2 else "train"
            new = [s for s in sentences(a) if s not in seen]
            seen.update(new)
            out[split] += new
        print({k: len(v) for k, v in out.items()})
        time.sleep(0.5)  # be polite to the API
    for split, sents in out.items():
        path = DATA / "wiki" / f"{split}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(sents) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
