"""Picture -> text lines (OpenCV) -> Amharic text (CRNN) -> English (NLLB)."""
import cv2
import numpy as np
from PIL import Image

# Layout front end in the app, set by the accuracy gate (scripts/eval_pipeline.py flags).
# Gate 2026-12-01, test CER all / hand: lines only 6.17% / 24.03%; --layout 6.25% / 24.53%;
# --layout --stamps 64.51% / 388% (stamp removal erases coloured-pen handwriting).
# LAYOUT failed narrowly (two handwritten lines split) but is on by decision: it reads
# multi-column and real documents much more completely (samples/photo_contract_closeup.jpg,
# test_doc3.jpg), at the cost of more junk lines from stamps and signatures (looks_amharic
# keeps most of them out of translation). STAMPS failed outright.
LAYOUT = True
STAMPS = False

def runs(mask):
    """(start, end) of each run of True values."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def split_lines(img, min_height=8):
    """Picture (scan, screenshot or phone photo) -> upright text-line crops, top to bottom.

    1. crop to the page: the largest bright region (drops phone UI / desk borders)
    2. upscale small pictures so text is tall enough to read
    3. adaptive threshold, so uneven lighting and shadows don't merge lines
    4. deskew: the angle whose row-ink profile is sharpest (±5°)
    5. follow each line across the page: find line centres in 8 vertical strips
       (narrow enough that a slanted or curved line stays separate), link them strip
       to strip, and straighten each line along its own path

    ponytail: single column only; side-by-side text (signature blocks, tables) comes
    out as merged lines. Needs a column/layout detector when that matters.
    """
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    _, bright = cv2.threshold(cv2.GaussianBlur(g, (9, 9), 0), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n > 1:
        x, y, w, h, area = stats[1 + stats[1:, 4].argmax()]
        if area > 0.3 * g.size:
            g = g[y:y + h, x:x + w]
    if np.median(g) < 128:                      # dark mode: make it dark text on light
        g = 255 - g
    if g.shape[1] < 1600:
        s = min(3.0, 1600 / g.shape[1])
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    # shadow correction: divide by the paper's own brightness (text removed by a max
    # filter wider than any stroke). Otherwise shadowed paper turns darker than mid-grey
    # and load_line mistakes it for light-on-dark text and flips it.
    paper = cv2.GaussianBlur(cv2.dilate(g, np.ones((25, 25), np.uint8)), (0, 0), 15)
    g = (g.astype(np.float32) / np.maximum(paper, 1) * 255).clip(0, 255).astype(np.uint8)
    ink =cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 15)

    centre = (g.shape[1] / 2, g.shape[0] / 2)
    rotate = lambda a, im, fill: cv2.warpAffine(im, cv2.getRotationMatrix2D(centre, a, 1), im.shape[::-1],
                                               borderValue=fill)
    angle = max(np.arange(-5, 5.01, 0.2), key=lambda a: np.var(rotate(a, ink, 0).sum(1)))
    g, ink = rotate(angle, g, 255), rotate(angle, ink, 0)

    return [Image.fromarray(im) for im in follow_lines(g, ink, min_height)]


def peaks(p, sep, thr):
    """Local maxima of p (highest within ±sep) above `thr`; gaps between lines aren't peaks."""
    q, out = p.copy(), []
    while (i := int(q.argmax())) and q[i] > thr:
        if p[i] >= p[max(0, i - sep):i + sep + 1].max():
            out.append(i)
        q[max(0, i - sep):i + sep + 1] = 0
    return sorted(out)


def follow_lines(g, ink, min_height=8, strips=8):
    """Grey page + ink mask -> straightened line images, top to bottom."""
    h, w = ink.shape
    sw = w // strips
    cols = [ink[:, k * sw:(k + 1) * sw].mean(1) for k in range(strips)]   # ink share per row, per strip
    heights = [b - a for c in cols for a, b in runs(c > 0.02) if b - a >= min_height]
    if not heights:
        return []
    typical = int(np.median(heights))                  # height of one line's ink
    # smooth over a whole line height: Ethiopic letters' top and bottom strokes would
    # otherwise give two peaks per line
    win = np.ones(typical) / typical
    centres = [peaks(np.convolve(c, win, "same"), int(typical * 0.75), 0.03) for c in cols]

    ref = max(range(strips), key=lambda k: len(centres[k]))
    pitch = np.median(np.diff(centres[ref])) if len(centres[ref]) > 1 else typical * 1.5
    paths = [{ref: y} for y in centres[ref]]
    for order in (range(ref + 1, strips), range(ref - 1, -1, -1)):
        for k in order:
            free = list(centres[k])
            for path in sorted(paths, key=lambda p: p[min(p, key=lambda j: abs(j - k))]):
                y = path[min(path, key=lambda j: abs(j - k))]     # nearest strip this line was seen in
                if free:
                    j = int(np.argmin([abs(f - y) for f in free]))
                    if abs(free[j] - y) < 0.5 * pitch:
                        path[k] = free.pop(j)
            paths += [{k: y} for y in free]               # lines that start in this strip

    half = int(max(0.6 * typical, 0.55 * pitch))
    xs = np.arange(w, dtype=np.float32)
    dy = np.arange(-half, half + 1, dtype=np.float32)[:, None]
    out = []
    for path in paths:
        ks = sorted(path)
        yc = np.interp(xs, [(k + 0.5) * sw for k in ks], [path[k] for k in ks]).astype(np.float32)
        band = cv2.remap(g, np.broadcast_to(xs, (len(dy), w)).copy(), yc[None] + dy, cv2.INTER_LINEAR,
                         borderValue=255)
        out.append((yc[w // 2], band))                     # load_line trims the sides
    return [band for _, band in sorted(out, key=lambda t: t[0])]


def cut(img, layout=True, stamps=False):
    """Picture -> line crops in reading order. With `layout`, the page is first split into
    text blocks (amtrans/layout.py: columns, rules and logos handled) and each block is cut
    into lines; `stamps` also erases coloured stamps first."""
    if not layout:
        return split_lines(img)
    from amtrans.layout import text_blocks
    return [line for block in text_blocks(img, remove_stamps=stamps) for line in split_lines(block)]


def looks_amharic(s, min_letters=5, min_share=0.7):
    """At least 5 Ethiopic letters, and most non-space characters letters or digits
    (Ethiopic punctuation like ። counts against, so lines of junk and stops fail)."""
    chars = [c for c in s if not c.isspace()]
    ethiopic = sum("ሀ" <= c <= "ፚ" or "ᎀ" <= c <= "᎟" or "ⶀ" <= c <= "⷟"
                   for c in chars)
    digits = sum(c.isdigit() or "፩" <= c <= "፼" for c in chars)
    return ethiopic >= min_letters and (ethiopic + digits) >= min_share * len(chars)


class Pipeline:
    def __init__(self, ckpt):
        from amtrans.ocr import Reader
        from amtrans.translate import Translator, sentences
        self.read, self.translate, self.sentences = Reader(ckpt), Translator(), sentences

    def ocr(self, img: Image.Image):
        """Picture -> recognised Amharic lines, in reading order."""
        return self.read(cut(img, LAYOUT, STAMPS))

    def __call__(self, img: Image.Image):
        amharic = self.ocr(img)
        # skip OCR junk (stamps, signatures, merged lines): NLLB invents English for it
        sents = [s for s in self.sentences(amharic) if looks_amharic(s)]
        return "\n".join(amharic), "\n".join(self.translate(sents)) if sents else ""
