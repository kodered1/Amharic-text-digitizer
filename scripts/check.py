"""Smoke test for the logic pieces; run after installing requirements:
    python -m scripts.check
"""
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from amtrans.ocr import CRNN, H, Charset, levenshtein, load_line
from amtrans.pipeline import cut, looks_amharic, split_lines
from amtrans import search
from amtrans.search import DocStore, public_url, rank, term_frequencies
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
assert len(cut(page, layout=True)) == 3, len(cut(page, layout=True))
columns = Image.new("RGB", (1000, 200), "white")                 # two columns side by side
for x in (20, 560):
    for y in (20, 80, 140):
        ImageDraw.Draw(columns).text((x, y), "ሰላም ለዓለም ሁሉ", font=font, fill="black")
assert len(cut(columns, layout=False)) == 3                        # line follower merges the columns
assert len(cut(columns, layout=True)) == 6, len(cut(columns, layout=True))   # layout keeps them apart
assert looks_amharic("ደካማ ቀበሌ በአህያ ይወረራል።") and looks_amharic("ብር 7,800.00/ሰባት ሺህ")
assert not looks_amharic("3z, 3: ,: , , ,") and not looks_amharic("-ቆሞቶ ።። ል። - ከ። 1 .ም")

doc = lambda i, text: {"docId": i, "docName": f"d{i}", "ocrText": text, "termFrequencies": term_frequencies(text)}
assert [r["docId"] for r in rank("መኪና", [doc(1, "መኪና ፈጣን ነው")])] == [1]   # a lone document is findable
hits = rank("መኪና", [doc(1, "መኪና ፈጣን ነው"), doc(1, "ቤት ትልቅ ነው")])   # same docId must not collide
assert [r["content"] for r in hits] == ["መኪና ፈጣን ነው"], hits
assert rank("መኪና", [doc(1, "መኪና ፈጣን"), doc(2, "መኪና ቀይ")])                 # a term in every document still counts
for url in ("http://127.0.0.1/a.png", "http://localhost/a.png", "http://169.254.169.254/latest",
            "http://10.0.0.5/a.png", "http://[::1]/a.png", "http://[::ffff:127.0.0.1]/a.png", "ftp://x.org/a"):
    try:
        public_url(url)
        raise AssertionError(f"not refused: {url}")
    except ValueError:
        pass
with tempfile.TemporaryDirectory() as tmp:
    store = DocStore(Path(tmp) / "docs.json")
    store.add(doc("a", "መኪና"))
    store.add(doc("a", "ቤት"))                                           # same picture again replaces it
    store.add(doc("b", "ውሃ"))
    assert [d["ocrText"] for d in DocStore(Path(tmp) / "docs.json").docs] == ["ቤት", "ውሃ"]

    class RedirectToLocalhost:   # a public server answering 302 -> localhost
        is_redirect, headers = True, {"location": "http://127.0.0.1/x.png"}
        close = lambda self: None
    real_get, search.requests.get = search.requests.get, lambda url, **kw: RedirectToLocalhost()
    try:
        search.download_image("http://1.1.1.1/a.png", Path(tmp) / "x")
        raise AssertionError("followed a redirect to localhost")
    except ValueError as error:
        assert "public" in str(error), error
    finally:
        search.requests.get = real_get
print("all checks passed")
