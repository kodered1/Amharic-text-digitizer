"""Generate extra training lines: Amharic text rendered with PIL in 5 Ethiopic fonts,
with light degradation (tilt, blur, noise, contrast). Train only, never test.

Text: Fidel train-side lines (fidel/text_train.txt) + Wikipedia train sentences.
Ethiopic syllables are precomposed code points, so PIL needs no complex shaping.
"""
import argparse
import random
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from amtrans import DATA, write_tsv
from amtrans.ocr import H

GF = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONT_URLS = [GF + "notosansethiopic/NotoSansEthiopic%5Bwdth,wght%5D.ttf",
             GF + "notoserifethiopic/NotoSerifEthiopic%5Bwdth,wght%5D.ttf",
             GF + "abyssinicasil/AbyssinicaSIL-Regular.ttf",
             GF + "menbere/Menbere%5Bwght%5D.ttf"]
NP = np.random.default_rng(2)


def fonts():
    paths = [r"C:\Windows\Fonts\ebrima.ttf"]
    for url in FONT_URLS:
        path = DATA / "fonts" / url.rsplit("/", 1)[-1].replace("%5B", "[").replace("%5D", "]")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)
        paths.append(str(path))
    return paths


def render(text, font, rng):
    l, t, r, b = font.getbbox(text)
    pad = rng.randint(2, 12)
    ink, paper = rng.randint(0, 70), rng.randint(190, 255)
    img = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), paper)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=ink)
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, expand=True, fillcolor=paper)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    img = img.resize((max(1, round(img.width * H / img.height * rng.uniform(0.85, 1.15))), H), Image.BILINEAR)
    if rng.random() < 0.5:
        a = np.asarray(img, dtype=np.float32) + NP.normal(0, rng.uniform(3, 15), (img.height, img.width))
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=50000)
    args = ap.parse_args()
    rng = random.Random(2)
    texts = (DATA / "fidel" / "text_train.txt").read_text(encoding="utf-8").split("\n")
    texts += (DATA / "wiki" / "train.txt").read_text(encoding="utf-8").split("\n")
    texts = [t for t in texts if t]
    faces = fonts()
    cache = {}
    rows = []
    for i in range(args.n):
        words = rng.choice(texts).split()
        k = rng.randint(1, min(len(words), 14))  # random span: short and long lines
        start = rng.randint(0, len(words) - k)
        text = " ".join(words[start:start + k])
        key = (rng.choice(faces), rng.choice([28, 36, 44]))
        font = cache.get(key) or cache.setdefault(key, ImageFont.truetype(*key))
        rel = f"synth/train/{i // 1000:03d}/{i:06d}.png"
        (DATA / rel).parent.mkdir(parents=True, exist_ok=True)
        render(text, font, rng).save(DATA / rel)
        rows.append((rel, text, "synth"))
        if (i + 1) % 5000 == 0:
            print(f"{i + 1}/{args.n}")
    write_tsv(DATA / "synth" / "labels_train.tsv", rows)


if __name__ == "__main__":
    main()
