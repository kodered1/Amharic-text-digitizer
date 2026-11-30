"""Smoke test for the logic pieces; run after installing requirements:
    python -m scripts.check
"""
from PIL import Image, ImageDraw, ImageFont

from amtrans.ocr import CRNN, H, Charset, levenshtein, load_line
from amtrans.pipeline import looks_amharic, split_lines
from amtrans.translate import chunks, sentences

words = lambda s: len(s.split())
assert chunks("ሀ ለ ሐ", words, 5) == ["ሀ ለ ሐ"]
assert chunks("ሀ ለ፣ ሐ መ ሠ ረ ሲሆን ሰ ሸ", words, 4) == ["ሀ ለ፣", "ሐ መ ሠ", "ረ ሲሆን ሰ ሸ"]
long = " ".join(["ቃል"] * 23) + " ሲሆን " + " ".join(["ሌላ"] * 5)
parts = chunks(long, words, 10)
assert all(words(p) <= 10 for p in parts) and " ".join(parts) == long, parts
assert levenshtein("ሰላም", "ሰላም") == 0
assert levenshtein("ሰላም", "ሰለም") == 1
assert levenshtein("", "abc") == 3

cs = Charset("ሰላም ")
assert cs.decode([0, 1, 1, 0, 2, 0, 2, 3]) == "ሰላላም"
assert cs.encode("ሰላም!") == [1, 2, 3]

assert sentences(["ሰላም ነው። እንዴት", "ነህ፧ ደህና"]) == ["ሰላም ነው።", "እንዴት ነህ፧", "ደህና"]

x = load_line(Image.new("L", (300, 60), 255))
assert x.shape == (1, H, 240), x.shape  # 300x60 scaled to height 48
logits = CRNN(len(cs.chars))(x[None])
assert logits.shape == (1, 240 // 4, len(cs.chars) + 1), logits.shape

page = Image.new("RGB", (600, 200), "white")
font = ImageFont.truetype(r"C:\Windows\Fonts\ebrima.ttf", 28)
for y in (20, 80, 140):
    ImageDraw.Draw(page).text((20, y), "ሰላም ለዓለም ሁሉ", font=font, fill="black")
assert len(split_lines(page)) == 3, len(split_lines(page))
assert looks_amharic("ደካማ ቀበሌ በአህያ ይወረራል።") and looks_amharic("ብር 7,800.00/ሰባት ሺህ")
assert not looks_amharic("3z, 3: ,: , , ,") and not looks_amharic("-ቆሞቶ ።። ል። - ከ። 1 .ም")
print("all checks passed")
