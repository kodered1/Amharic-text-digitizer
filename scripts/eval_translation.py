"""Score NLLB on HornMT's 2,030 professionally translated Amharic-English pairs
(CC BY 4.0). Prints BLEU and chrF; saves predictions to runs/hornmt_pred.txt.
"""
import argparse
import time
import urllib.request

import sacrebleu

from amtrans import DATA, RUNS
from amtrans.translate import Translator

BASE = "https://raw.githubusercontent.com/asmelashteka/HornMT/main/data/"


def lines(name):
    path = DATA / "hornmt" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + name, path)
    return path.read_text(encoding="utf-8").splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N pairs (quick check)")
    args = ap.parse_args()
    src, ref = lines("amh.txt"), lines("eng.txt")
    assert len(src) == len(ref), (len(src), len(ref))
    src, ref = src[:args.limit], ref[:args.limit]
    t0 = time.time()
    hyp = Translator()(src)
    print(f"{len(src)} sentences in {time.time() - t0:.0f}s")
    print(sacrebleu.corpus_bleu(hyp, [ref]))
    print(sacrebleu.corpus_chrf(hyp, [ref]))
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "hornmt_pred.txt").write_text("\n".join(hyp) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
