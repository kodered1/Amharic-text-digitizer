"""Screenshot-style test/train lines: Wikipedia sentences rendered in the installed
Edge browser (Playwright, channel="msedge", so no browser download) and captured.

Five typefaces: Ebrima (local) plus Noto Sans/Serif Ethiopic, Abyssinica SIL and
Menbere from Google Fonts.
"""
import argparse
import random

from playwright.sync_api import sync_playwright

from amtrans import DATA, write_tsv

FONTS = ["Ebrima", "Noto Sans Ethiopic", "Noto Serif Ethiopic", "Abyssinica SIL", "Menbere"]
PAGE = """<html><head>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+Ethiopic&family=Noto+Serif+Ethiopic&family=Abyssinica+SIL&family=Menbere&display=block">
</head><body style="margin:0;background:#fff"><span id="t" style="display:inline-block;white-space:nowrap"></span></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--test", type=int, default=100)
    args = ap.parse_args()
    rng = random.Random(1)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 2400, "height": 400})
        page.set_content(PAGE, wait_until="networkidle")
        for split, n in [("train", args.train), ("test", args.test)]:
            sents = (DATA / "wiki" / f"{split}.txt").read_text(encoding="utf-8").split("\n")
            sents = [s for s in sents if s][:n]
            if len(sents) < n:
                raise SystemExit(f"only {len(sents)} wiki/{split} sentences; run fetch_wiki first")
            rows = []
            for i, text in enumerate(sents):
                dark = rng.random() < 0.2
                fg, bg = ("#e8e8e8", "#1e1e1e") if dark else (rng.choice(["#000", "#222", "#333", "#1a3d6e"]), rng.choice(["#fff", "#f5f5f5", "#fffbe6"]))
                page.evaluate(
                    """([text, font, size, fg, bg, pad]) => {
                        const t = document.getElementById('t');
                        t.textContent = text;
                        Object.assign(t.style, {fontFamily: `'${font}'`, fontSize: size + 'px',
                            color: fg, background: bg, padding: pad + 'px ' + (pad * 2) + 'px'});
                        return document.fonts.ready.then(() => 0);
                    }""",
                    [text, rng.choice(FONTS), rng.randint(14, 32), fg, bg, rng.randint(2, 10)])
                rel = f"screens/{split}/{i:05d}.png"
                (DATA / rel).parent.mkdir(parents=True, exist_ok=True)
                page.locator("#t").screenshot(path=str(DATA / rel))
                rows.append((rel, text, "screen"))
            write_tsv(DATA / "screens" / f"labels_{split}.tsv", rows)
            print(f"{split}: {len(rows)} screenshots")
        browser.close()


if __name__ == "__main__":
    main()
