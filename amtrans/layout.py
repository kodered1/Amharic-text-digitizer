"""Amharic OCR for real-world documents.

Public API (unchanged): ``extract_amharic_text(image_path) -> str``

Pipeline
--------
1. Load + cap resolution
2. Remove coloured marks (stamps, pen, highlighter) using chroma distance from the paper colour
3. Flatten uneven lighting / shadows
4. Deskew
5. Layout analysis: erase ruling lines and non-text blobs (frames, logos, rings, photos),
   then find text blocks and put them in reading order (recursive XY-cut, multi-column safe)
6. OCR each block separately at a normalised text height (amh+eng, so English is
   recognised as English instead of being forced into Ethiopic garbage)
7. Script filter: drop English blocks / lines / words, drop low-confidence junk
8. Re-assemble paragraphs and return clean Amharic text

Every threshold is a constant below so it can be tuned on real documents.
Set OCR_DEBUG_DIR=/some/dir to dump the intermediate images.
"""

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pytesseract import Output

log = logging.getLogger(__name__)

# Windows installs keep the binary off PATH. Docker and Linux put it on PATH.
_tesseract_cmd = os.environ.get("TESSERACT_CMD")
if not _tesseract_cmd and os.name == "nt":
    _windows_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(_windows_default):
        _tesseract_cmd = _windows_default
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd


# --------------------------------------------------------------------------- #
# Tunable settings
# --------------------------------------------------------------------------- #
def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# amh first: Tesseract tries the first language, and only falls back to the next one
# for words it is unsure about. English words therefore come out as real English.
OCR_LANGUAGE = os.environ.get("OCR_LANGUAGE", "amh+eng")

MAX_SIDE = 3600               # longest image side processed (memory / speed guard)
TARGET_TEXT_HEIGHT = 36       # Tesseract's LSTM is happiest around this glyph height (px)
STAMP_CHROMA = 38             # LAB distance from paper colour that counts as "coloured ink"
STAMP_MAX_FRACTION = 0.25     # more coloured pixels than this = coloured paper, skip removal

MIN_WORD_CONF = 35            # Ethiopic word below this confidence is discarded
MIN_LINE_CONF = 45            # mean Ethiopic word confidence a line needs
MIN_LINE_ETHIOPIC_RATIO = 0.3  # Ethiopic share of (Ethiopic + Latin) letters in a line
MIN_BLOCK_ETHIOPIC_LETTERS = 3

MAX_BLOCKS = 80               # above this the segmentation is noise -> whole-page fallback
TIME_BUDGET_SECONDS = _env_float("OCR_TIME_BUDGET", 90)   # gunicorn timeout is 120 s
WORKERS = int(_env_float("OCR_WORKERS", min(3, os.cpu_count() or 1)))
# Feed Tesseract a hard black/white crop instead of clean grey (try if grey underperforms).
BINARIZE_BLOCKS = os.environ.get("OCR_BINARIZE_BLOCKS", "").lower() in {"1", "true", "yes"}

_BASE_CONFIG = "--oem 1 -c tessedit_do_invert=0"

# --------------------------------------------------------------------------- #
# Script helpers
# --------------------------------------------------------------------------- #
_ETH_LETTER = re.compile(r"[\u1200-\u135F\u1380-\u138F\u2D80-\u2DDF\uAB00-\uAB2F]")
_ETH_NUMERAL = re.compile(r"[\u1369-\u137C]")
_LATIN_LETTER = re.compile(r"[A-Za-z\u00C0-\u024F]")
_DIGIT = re.compile(r"[0-9\u1369-\u137C]")
# Anything not Ethiopic, a digit, or ordinary punctuation is OCR noise inside an Amharic word.
_DISALLOWED = re.compile(r"[^\u1200-\u137F0-9.,:;?!()\-%/\"'\u201C\u201D\u2018\u2019\u00AB\u00BB]")
_SENTENCE_PUNCT = set("\u1361\u1362\u1363\u1364\u1365\u1366\u1367\u1368.,:;?!")
_NO_SPACE_BEFORE = re.compile(r"\s+([\u1362\u1363\u1364\u1365\u1367])")


@dataclass
class _Word:
    text: str
    conf: float
    left: int
    right: int


@dataclass
class _Line:
    words: list = field(default_factory=list)
    left: int = 0
    right: int = 0
    top: int = 0


# --------------------------------------------------------------------------- #
# Image preparation
# --------------------------------------------------------------------------- #
def _load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # honours EXIF rotation
    if image is None:
        raise ValueError(f"Could not load image: {path}")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        image = cv2.resize(image, (int(width * scale), int(height * scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def _coloured_mark_mask(bgr):
    """Mask of pixels whose colour differs strongly from the paper (stamps, pens)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
    a, b = lab[..., 1], lab[..., 2]
    chroma = np.sqrt((a - np.median(a)) ** 2 + (b - np.median(b)) ** 2)
    mask = chroma > STAMP_CHROMA
    fraction = float(mask.mean())
    if fraction < 0.0005 or fraction > STAMP_MAX_FRACTION:
        return None
    mask = mask.astype(np.uint8) * 255
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)


def _flatten_illumination(gray):
    """Divide by an estimate of the paper background: removes shadows and gradients."""
    height, width = gray.shape
    scale = min(1.0, 1000 / max(height, width))
    small = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((7, 7), np.uint8))   # erases dark text strokes
    small = cv2.medianBlur(small, 31)
    background = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def _otsu_ink(gray):
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return ink


def _estimate_skew(ink):
    """Projection-profile skew search, returns the angle (degrees) to rotate by."""
    height, width = ink.shape
    scale = min(1.0, 900 / max(height, width))
    small = cv2.resize(ink, (max(1, int(width * scale)), max(1, int(height * scale))),
                       interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(small > 64)
    if len(ys) < 300:
        return 0.0
    ys = ys.astype(np.float32) - ys.mean()
    xs = xs.astype(np.float32) - xs.mean()

    def sharpness(angle):
        rad = np.deg2rad(angle)
        projected = ys * np.cos(rad) - xs * np.sin(rad)
        hist = np.bincount((projected - projected.min()).astype(np.int64))
        return float(np.sum(np.diff(hist.astype(np.float64)) ** 2))

    coarse = max(np.arange(-12, 12.01, 1.0), key=sharpness)
    fine = max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=sharpness)
    return float(fine)


def _rotate(image, angle, fill):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def _prepare_page(bgr, remove_stamps=True):
    """Return (clean grey page, ink mask): stamps removed, lighting flattened, deskewed."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = _flatten_illumination(gray)
    marks = _coloured_mark_mask(bgr) if remove_stamps else None
    if marks is not None:
        # Coloured ink is bright in at least one channel, black text is dark in all three.
        # Whiten only the bright pixels so text under/through a stamp survives.
        bright = _flatten_illumination(bgr.max(axis=2)) > 130   # relative to local paper
        gray[(marks > 0) & bright] = 255

    angle = _estimate_skew(_otsu_ink(gray))
    if abs(angle) >= 0.3:
        gray = _rotate(gray, angle, 255)
    return gray, _otsu_ink(gray)


# --------------------------------------------------------------------------- #
# Layout analysis
# --------------------------------------------------------------------------- #
def _text_height(ink):
    """Typical glyph height in px (robust to dots, punctuation and noise)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = (heights >= 5) & (areas >= 10) & (widths < ink.shape[1] * 0.5)
    heights = heights[keep]
    if len(heights) < 3:
        return None
    p75 = np.percentile(heights, 75)
    # upper-middle of the glyph heights ~ full line height (ascender-to-descender for Latin,
    # whole glyph for Ethiopic), so line-merging kernels bridge the real inter-line gap
    return float(np.clip(np.percentile(heights[heights >= 0.5 * p75], 75), 6, 250))


def _erase_non_text(ink, th):
    """Remove ruling lines and big non-glyph components. Returns (clean ink, removed mask)."""
    height, width = ink.shape
    long_run = int(max(6 * th, 20))

    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(long_run, int(width * 0.05)), 1)))
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(long_run, int(height * 0.04)))))
    removed = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))

    work = ink.copy()
    work[removed > 0] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    # A glyph is never 8 text-heights wide AND tall: frames, rings, logos, photos, blobs.
    blob_ids = np.nonzero((widths > 8 * th) & (heights > 8 * th))[0]
    blob_ids = blob_ids[blob_ids != 0]
    if len(blob_ids):
        blobs = np.isin(labels, blob_ids).astype(np.uint8) * 255
        blobs = cv2.dilate(blobs, np.ones((5, 5), np.uint8))
        removed = cv2.bitwise_or(removed, blobs)
        work[blobs > 0] = 0
    return work, removed


def _merge_inline(boxes, th):
    """Join boxes that sit on the same line(s) with only a word-sized gap between them.

    Big headings have word gaps wider than the body-text kernel, so they split into pieces;
    column gutters are far wider than a word gap and are never bridged.
    """
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah = boxes[i]
                bx, by, bw, bh = boxes[j]
                overlap = min(ay + ah, by + bh) - max(ay, by)
                gap = max(ax, bx) - min(ax + aw, bx + bw)
                smaller = min(ah, bh)
                if (max(ah, bh) <= 3.2 * th and overlap >= 0.5 * smaller
                        and gap < 1.2 * smaller):   # single-line pieces only
                    x0, y0 = min(ax, bx), min(ay, by)
                    x1, y1 = max(ax + aw, bx + bw), max(ay + ah, by + bh)
                    boxes[i] = [x0, y0, x1 - x0, y1 - y0]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def _find_blocks(work, th, widen=1.0):
    """Bounding boxes (x, y, w, h) of text regions."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(3, int(1.2 * th * widen)), max(3, int(1.0 * th * widen))))
    merged = cv2.dilate(work, kernel)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < th or h < 0.6 * th:
            continue
        if cv2.countNonZero(work[y:y + h, x:x + w]) < 0.3 * th * th:
            continue
        boxes.append((x, y, w, h))
    return _merge_inline(boxes, th)


def _split_axis(boxes, axis, gap):
    start = (lambda b: b[1]) if axis == "y" else (lambda b: b[0])
    end = (lambda b: b[1] + b[3]) if axis == "y" else (lambda b: b[0] + b[2])
    boxes = sorted(boxes, key=start)
    groups, current_end = [[boxes[0]]], end(boxes[0])
    for box in boxes[1:]:
        if start(box) > current_end + gap:
            groups.append([box])
        else:
            groups[-1].append(box)
        current_end = max(current_end, end(box))
    return groups


def _reading_order(boxes, th):
    """Recursive XY-cut: full-width headers first, then columns left to right."""
    if len(boxes) <= 1:
        return list(boxes)
    for axis, gap in (("y", 0.3 * th), ("x", 1.0 * th)):
        groups = _split_axis(boxes, axis, gap)
        if len(groups) > 1:
            return [box for group in groups for box in _reading_order(group, th)]
    return sorted(boxes, key=lambda b: (b[1], b[0]))


# --------------------------------------------------------------------------- #
# Recognition + script filtering
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _resolve_language():
    wanted = [code for code in OCR_LANGUAGE.split("+") if code]
    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception:  # pragma: no cover - older tesseract / odd installs
        return OCR_LANGUAGE
    usable = [code for code in wanted if code in installed]
    if "amh" not in usable:
        raise RuntimeError("Tesseract language data 'amh' is not installed")
    if len(usable) < len(wanted):
        log.warning("Missing tesseract language data: %s", set(wanted) - set(usable))
    return "+".join(usable)


def _recognise(image, psm, deadline):
    """Run Tesseract and return {group: [_Line]} with raw (unfiltered) words."""
    remaining = max(5, int(deadline - time.monotonic()))
    data = pytesseract.image_to_data(
        image, lang=_resolve_language(), config=f"{_BASE_CONFIG} --psm {psm}",
        output_type=Output.DICT, timeout=remaining)

    groups, index = {}, {}
    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not text or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        left = int(data["left"][i])
        word = _Word(text, conf, left, left + int(data["width"][i]))
        if key not in index:
            index[key] = _Line(top=int(data["top"][i]))
            groups.setdefault(key[0], []).append(index[key])
        index[key].words.append(word)
    return groups


def _clean_token(word):
    """Return the cleaned token to keep, or None to drop it."""
    has_ethiopic = bool(_ETH_LETTER.search(word.text))
    has_latin = bool(_LATIN_LETTER.search(word.text))
    cleaned = _DISALLOWED.sub("", word.text)
    if not cleaned:
        return None
    if has_ethiopic:
        # Latin lookalikes inside an Amharic word are OCR noise, already stripped above.
        return cleaned if word.conf >= MIN_WORD_CONF else None
    if has_latin:
        return None  # an English word: disregarded
    if _DIGIT.search(cleaned):
        return cleaned if word.conf >= 50 else None
    if all(ch in _SENTENCE_PUNCT for ch in cleaned):
        return cleaned if word.conf >= 40 else None
    return None


def _filter_line(line):
    """Apply the script / confidence rules. Returns the kept line or None."""
    eth_letters = latin_letters = 0
    kept, eth_confs = [], []
    for word in line.words:
        if word.conf >= 20:
            eth_letters += len(_ETH_LETTER.findall(word.text))
            latin_letters += len(_LATIN_LETTER.findall(word.text))
        token = _clean_token(word)
        if token is None:
            continue
        if _ETH_LETTER.search(token):
            eth_confs.append(word.conf)
        kept.append(_Word(token, word.conf, word.left, word.right))

    if not eth_confs:
        return None
    if eth_letters / max(1, eth_letters + latin_letters) < MIN_LINE_ETHIOPIC_RATIO:
        return None  # an English line with a stray false-positive Ethiopic word
    mean_conf = sum(eth_confs) / len(eth_confs)
    if mean_conf < MIN_LINE_CONF:
        return None
    total_letters = sum(len(_ETH_LETTER.findall(w.text)) for w in kept)
    if total_letters <= 2 and mean_conf < 70:
        return None  # lone fragment, almost certainly a stamp / logo / smudge

    # drop leading/trailing neutral tokens (digits only etc.) that are not next to Amharic
    first = next(i for i, w in enumerate(kept) if _ETH_LETTER.search(w.text))
    last = max(i for i, w in enumerate(kept) if _ETH_LETTER.search(w.text))
    kept = [w for i, w in enumerate(kept) if first - 1 <= i <= last + 1]
    return _Line(words=kept, left=min(w.left for w in kept),
                 right=max(w.right for w in kept), top=line.top)


def _join_words(words):
    text = " ".join(w.text for w in words)
    text = _NO_SPACE_BEFORE.sub(r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _assemble(lines, unit):
    """Turn filtered lines of one block into text: re-flow wrapped lines, keep short lines.

    ``unit`` is the typical glyph height in these coordinates (used for geometry rules).
    """
    if not lines:
        return ""
    right_edge = max(line.right for line in lines)
    left_edge = sorted(line.left for line in lines)[len(lines) // 2]

    out, previous_full = [], True
    for index, line in enumerate(lines):
        text = _join_words(line.words)
        indented = line.left > left_edge + 1.5 * unit
        if index == 0:
            out.append(text)
        elif previous_full and not indented:
            out[-1] += " " + text            # wrapped continuation of the same paragraph
        else:
            out.append(("\n" if not indented else "\n\n") + text)
        previous_full = line.right >= right_edge - 1.5 * unit
    return "".join(out)


def _letters_in(text):
    return len(_ETH_LETTER.findall(text))


def _filter_and_assemble(groups, unit):
    """groups: {group: [_Line]}  ->  list of paragraph-blocks of clean Amharic text."""
    texts = []
    for key in sorted(groups):
        kept = [f for f in (_filter_line(line) for line in groups[key]) if f is not None]
        text = _assemble(kept, unit)
        if _letters_in(text) >= MIN_BLOCK_ETHIOPIC_LETTERS:
            texts.append(text)
    return texts


# --------------------------------------------------------------------------- #
# Per-block / per-page OCR drivers
# --------------------------------------------------------------------------- #
def _prepare_crop(gray, ink, box, global_th):
    x, y, w, h = box
    pad = int(0.35 * global_th)
    height, width = gray.shape
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
    crop, ink_crop = gray[y0:y1, x0:x1], ink[y0:y1, x0:x1]

    local_th = _text_height(ink_crop) or global_th
    scale = float(np.clip(TARGET_TEXT_HEIGHT / local_th, 0.5, 3.0))
    if abs(scale - 1) > 0.1:
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=interpolation)
    if BINARIZE_BLOCKS:
        crop = 255 - _otsu_ink(cv2.GaussianBlur(crop, (3, 3), 0))
    crop = cv2.copyMakeBorder(crop, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
    single_line = h < 1.9 * local_th
    return crop, (7 if single_line else 6)


def _ocr_block(gray, ink, box, global_th, deadline):
    if time.monotonic() > deadline:
        log.warning("OCR time budget exhausted, skipping a block")
        return ""
    crop, psm = _prepare_crop(gray, ink, box, global_th)
    try:
        groups = _recognise(crop, psm, deadline)
    except RuntimeError as error:  # Tesseract timeout
        log.warning("Block OCR failed: %s", error)
        return ""
    merged = [line for key in sorted(groups) for line in groups[key]]  # one block = one group
    texts = _filter_and_assemble({0: merged}, TARGET_TEXT_HEIGHT)
    return "\n".join(texts)


def _ocr_whole_page(gray, global_th, deadline):
    """Fallback: let Tesseract's own layout analysis (PSM 3) handle the page."""
    scale = float(np.clip(TARGET_TEXT_HEIGHT / global_th, 0.5, 2.0))
    page = cv2.resize(gray, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    page = cv2.copyMakeBorder(page, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    groups = _recognise(page, 3, deadline)
    return _filter_and_assemble(groups, TARGET_TEXT_HEIGHT)


def _dump_debug(clean, work, boxes, kept_flags):
    debug_dir = os.environ.get("OCR_DEBUG_DIR")
    if not debug_dir:
        return
    out = Path(debug_dir)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "1_clean.png"), clean)
    cv2.imwrite(str(out / "2_ink_for_layout.png"), work)
    overlay = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
    for number, (box, kept) in enumerate(zip(boxes, kept_flags), start=1):
        x, y, w, h = box
        colour = (0, 160, 0) if kept else (0, 0, 220)   # green = kept, red = dropped
        cv2.rectangle(overlay, (x, y), (x + w, y + h), colour, 2)
        cv2.putText(overlay, str(number), (x, max(15, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.imwrite(str(out / "3_blocks_reading_order.png"), overlay)


def extract_amharic_text(image_path):
    """Extract only the Amharic text from a local image path."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    # One thread per Tesseract process: we run several processes in parallel ourselves.
    # Set here, not at import, so importing this module for text_blocks leaves torch alone.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    deadline = time.monotonic() + TIME_BUDGET_SECONDS
    _resolve_language()  # fail fast with a clear message if amh data is missing

    clean, ink = _prepare_page(_load_image(path))
    global_th = _text_height(ink)
    if global_th is None:
        return ""  # blank page

    work, removed = _erase_non_text(ink, global_th)
    page = clean.copy()
    page[removed > 0] = 255   # frames, rings, rules and logos never reach Tesseract

    boxes = _reading_order(_find_blocks(work, global_th), global_th)
    if len(boxes) > MAX_BLOCKS:   # too fragmented: merge harder once
        boxes = _reading_order(_find_blocks(work, global_th, widen=2.0), global_th)

    texts = []
    if 0 < len(boxes) <= MAX_BLOCKS:
        with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool:
            results = list(pool.map(
                lambda box: _ocr_block(page, work, box, global_th, deadline), boxes))
        texts = [text for text in results if text]
        _dump_debug(clean, work, boxes, [bool(r) for r in results])

    if not texts:  # segmentation found nothing usable: let Tesseract try the whole page
        log.info("Block OCR empty (%d blocks), using whole-page fallback", len(boxes))
        texts = _ocr_whole_page(page, global_th, deadline)

    return "\n\n".join(texts).replace("\x0c", "").strip()


def text_blocks(img, remove_stamps=False):
    """PIL picture -> PIL crops of its text blocks in reading order, for the CRNN pipeline.

    The same layout analysis as extract_amharic_text: lighting flattened, deskewed, ruling
    lines / frames / logos erased, blocks ordered by recursive XY-cut (columns left to
    right). Coloured-stamp removal is off by default: on our test set it fires on every
    anti-aliased screenshot. Degenerate pages come back whole.
    """
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    height, width = bgr.shape[:2]
    if max(height, width) > MAX_SIDE:
        scale = MAX_SIDE / max(height, width)
        bgr = cv2.resize(bgr, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    if np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) < 128:   # dark mode: dark text on light
        bgr = 255 - bgr

    clean, ink = _prepare_page(bgr, remove_stamps)
    global_th = _text_height(ink)
    if global_th is None:
        return [img]
    work, removed = _erase_non_text(ink, global_th)
    page = clean.copy()
    page[removed > 0] = 255

    boxes = _reading_order(_find_blocks(work, global_th), global_th)
    if len(boxes) > MAX_BLOCKS:
        boxes = _reading_order(_find_blocks(work, global_th, widen=2.0), global_th)
    if not 0 < len(boxes) <= MAX_BLOCKS:
        return [Image.fromarray(page)]
    pad = int(0.35 * global_th)
    return [Image.fromarray(page[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad])
            for x, y, w, h in boxes]
