# Architecture

This document describes the stages of the system (layout, line segmentation,
recognition, translation and search) and the reasons behind each design choice. Code
references point to the functions that implement each step.

The system merges two projects: this picture translator and the Amharic text digitizer
by our team member kodered1. The digitizer contributed the layout front end
(`amtrans/layout.py`), the stemmer and search (`amtrans/search.py`) and the JSON API
design; its Tesseract OCR is kept only as the evaluation baseline.

```mermaid
flowchart TD
    P[Picture: PIL image] --> L["text_blocks()<br/>amtrans/layout.py"]
    L -->|text blocks in reading order| S["split_lines()<br/>amtrans/pipeline.py"]
    S -->|list of line images| R["Reader()<br/>amtrans/ocr.py"]
    R -->|list of Amharic strings| T["sentences()<br/>amtrans/translate.py"]
    T -->|sentences| J["looks_amharic()<br/>filter junk"]
    J -->|clean sentences| N["Translator()<br/>NLLB-200"]
    N --> O[English text]
    R --> A[Amharic text]
    A --> F["term_frequencies()<br/>amtrans/search.py"]
    F --> D[("DocStore<br/>runs/docs.json")]
    D --> Q["rank()<br/>TF-IDF search"]
```

The chain is the `Pipeline` class in [`amtrans/pipeline.py`](../amtrans/pipeline.py).
`Pipeline.ocr(img)` returns the recognised lines; calling the pipeline with a PIL image
returns `(amharic, english)`. Both go through `cut(img, LAYOUT, STAMPS)`, which runs the
layout front end (when `LAYOUT` is on) and then the line segmentation inside each block.

---

## 1. Line segmentation

**Function:** `split_lines(img, min_height=8)` in [`amtrans/pipeline.py`](../amtrans/pipeline.py)

The recogniser reads one line at a time, so a page must be cut into lines first. Deep
layout models were ruled out to keep the system small and CPU-friendly, so this stage
is classical image processing in OpenCV. It handles screenshots, scans and phone photos.

| Step | What it does | Why |
|---|---|---|
| 1. Crop to page | Otsu threshold on a blurred greyscale image; keep the largest bright connected region if it covers more than 30% of the picture. | Removes phone UI, desk edges and dark borders around a photographed page. |
| 2. Dark-mode flip | If the median brightness is under 128, invert. | Screenshots in dark mode become dark text on light, like everything else. |
| 3. Upscale | Pictures narrower than 1600 px are enlarged (up to 3×, bicubic). | Small text has too few pixels per stroke for thresholding and reading. |
| 4. Shadow correction | Estimate the paper's brightness with a 25×25 max filter (which erases strokes) plus a blur, then divide the image by it. | Shadows on phone photos would otherwise go darker than mid-grey and be mistaken for text or flip the polarity check. |
| 5. Adaptive threshold | Mean-C threshold, 41-px window. | Gives an ink mask that stays correct under uneven lighting. |
| 6. Deskew | Try angles from −5° to +5° in 0.2° steps; keep the one whose row-ink profile has the highest variance. | Text lines are sharpest (tall peaks, empty gaps) in the row profile when they are level. |
| 7. Line tracking | Split the page into 8 vertical strips. In each strip find line centres as peaks of the smoothed row-ink profile. Link centres strip to strip (nearest centre within half the line pitch). | A slanted or curled line drifts up or down across the page. Narrow strips keep each line separate, and linking them follows the line's real path. |
| 8. Straighten | Interpolate each line's centre across the full width and resample a band around it with `cv2.remap`. | Produces a flat, horizontal line image even from a curved page. |

The smoothing window in step 7 equals the median line height. Without it, Ethiopic
letters, whose strokes often cluster at the top and bottom of the line, give two peaks
per line.

On its own, `split_lines` handles single-column text only: side-by-side text comes out
as merged lines. The layout front end below fixes that.

### 1.1 Layout front end

**Function:** `text_blocks(img, remove_stamps=False)` in
[`amtrans/layout.py`](../amtrans/layout.py), called by `cut()` in
[`amtrans/pipeline.py`](../amtrans/pipeline.py). It reuses the digitizer's layout analysis.

| Step | What it does | Why |
|---|---|---|
| 1. Prepare | Cap the longest side at 3600 px; invert dark-mode pictures; flatten lighting (divide by a dilated, median-blurred background); deskew by projection-profile search (±12°, coarse then fine). | Same reasons as in `split_lines`, done once for the whole page. |
| 2. Text height | The 75th percentile of connected-component heights, ignoring specks and very wide components. | Every later threshold scales with it, so the analysis works at any resolution. |
| 3. Erase non-text | Morphological opening with long horizontal and vertical kernels removes ruling lines; components wider *and* taller than 8 text heights (frames, rings, logos, photos) are removed too. | Rules and frames would otherwise join blocks or be read as junk. |
| 4. Find blocks | Dilate the ink with a kernel about one text height wide, take bounding boxes of the merged regions, then join single-line pieces separated by only a word gap. | A word gap is bridged; a column gutter is not. Big headings, whose word gaps are wider, are joined back by the second step. |
| 5. Reading order | Recursive XY-cut: split by horizontal gaps first (full-width headers above columns), then by vertical gaps (columns left to right). | Multi-column pages are read column by column. |
| 6. Crop | Each block is cropped with a margin of 0.35 text heights and passed to `split_lines`. More than 80 blocks, or none, falls back to the whole page. | The line follower then works on one column at a time. |

`remove_stamps` would also whiten coloured stamps and pen marks (pixels far from the
paper colour in LAB space). It stays off: it erases handwriting written in coloured pen
(see [EVALUATION.md](EVALUATION.md#51-layout-front-end)).

**Trade-off:** the front end narrowly failed the accuracy gate (test CER 6.25% against
6.17%, because it splits two handwritten lines) and adds junk lines from stamps and
signatures. It is on by decision because it reads real and multi-column documents far
more completely. `LAYOUT = False` in `pipeline.py` turns it off.

## 2. Recognition (OCR)

**Code:** [`amtrans/ocr.py`](../amtrans/ocr.py): `load_line`, `crop_to_ink`, `CRNN`, `Charset`, `Reader`

### 2.1 Line preprocessing (`load_line`)

1. Convert to greyscale and trim blank margins (`crop_to_ink`). It uses percentiles of
   ink positions, so specks and thin page-edge lines don't widen the crop. This matters
   because Fidel line images are full page width (2480 px) with wide margins. Without
   the trim, handwritten text would be only about 15 px tall after resizing.
2. Resize to a height of **48 px**, keeping the aspect ratio. Lines wider than 3000 px
   are squashed to 3000.
3. If the median pixel is dark, invert (light text on dark background).
4. Scale to [−1, 1].

### 2.2 Model (`CRNN`)

A convolutional recurrent neural network trained with connectionist temporal
classification (CTC) loss, the standard architecture for line-level text recognition.

| Layer group | Output channels | Pooling | Feature map (H × W) |
|---|---|---|---|
| Input | 1 | | 48 × W |
| Conv 3×3 + BN + ReLU | 64 | 2×2 | 24 × W/2 |
| Conv 3×3 + BN + ReLU | 128 | 2×2 | 12 × W/4 |
| Conv 3×3 + BN + ReLU | 256 | | 12 × W/4 |
| Conv 3×3 + BN + ReLU | 256 | 2×1 | 6 × W/4 |
| Conv 3×3 + BN + ReLU | 512 | | 6 × W/4 |
| Conv 3×3 + BN + ReLU | 512 | 2×1 | 3 × W/4 |
| Conv 3×1 (no padding) + BN + ReLU, dropout 0.2 | 512 | | 1 × W/4 |
| BiLSTM, 2 layers, 256 hidden per direction, dropout 0.2 | 512 | | sequence of W/4 steps |
| Linear | 396 (395 characters + CTC blank) | | W/4 × 396 |

- **Parameters:** 8.6 million.
- **Pooling only in height after the second block** keeps horizontal resolution at
  W/4: one output step for every 4 input columns. Ethiopic syllables are wide enough
  that this gives several steps per character, which CTC needs.
- **Vocabulary:** 395 characters, built from training text only
  (`data/splits/charset.txt`): 295 Ethiopic code points (syllables, punctuation such as
  ። ፣ ፤ ፧, and Ethiopic numerals), plus 100 others: space, Arabic digits, ASCII
  punctuation and symbols, some Latin letters, and a few stray Greek and Hebrew
  characters that occur in the source text.

### 2.3 Decoding (`Charset.decode`)

Greedy CTC decoding: take the most likely class at each step, collapse repeats, and drop
blanks. Ethiopic syllables are precomposed Unicode code points (one code point per
syllable), so no shaping or reordering is needed after decoding.

### 2.4 Confidence

The evaluation (`scripts/eval_report.py`) defines a line's confidence as the mean softmax
probability of the chosen character over the steps that output a character. It
separates good and bad lines well. See [EVALUATION.md](EVALUATION.md#44-confidence-calibration).

## 3. Sentence handling

- `sentences(lines)` in [`amtrans/translate.py`](../amtrans/translate.py) joins all OCR
  lines and re-splits at Amharic sentence ends (`።`, `፧`) and at `!` and `?`. Line
  breaks in a picture fall mid-sentence, and translating half-sentences gives poor
  English.
- `looks_amharic(s)` in [`amtrans/pipeline.py`](../amtrans/pipeline.py) keeps a sentence
  only if it has at least 5 Ethiopic letters and at least 70% of its non-space characters
  are letters or digits. Stamps, signatures and mis-cut lines produce junk such as
  `-ቆሞቶ ።። ል።`, and NLLB invents confident English for input like that.

## 4. Translation

**Code:** `Translator` in [`amtrans/translate.py`](../amtrans/translate.py)

- **Model:** `facebook/nllb-200-distilled-600M`, used as released (no fine-tuning).
  Source language `amh_Ethi`, target `eng_Latn`.
- **Precision:** fp32 even on the GPU. On the GTX 1650, fp16 measured 3.4× *slower* with
  identical output, because that card has very little half-precision throughput.
- **Long sentences:** `chunks()` cuts any sentence over 80 tokens at `፣`, `፤` and after
  `ሲሆን` ("and, while"), and otherwise into equal runs of words. NLLB silently drops the
  middle of long inputs: one 310-token contract sentence lost two thirds of its content.
- **Generation settings:**

| Setting | Value | Reason |
|---|---|---|
| Beam search | 4 beams | Better than greedy at little cost. |
| Batch size | 4 | Fits the 4 GB GPU. |
| `max_new_tokens` | 1.5 × input length + 10 | Garbled input otherwise makes NLLB ramble to the limit, which overflows GPU memory into system RAM, and one photo takes minutes. |
| `no_repeat_ngram_size` | 3 | Stops loops like "SHARINE SHARINE …". |
| Truncation | 256 input tokens | Safety limit; chunking keeps real input far below it. |

## 5. Search

**Code:** [`amtrans/search.py`](../amtrans/search.py), from the digitizer.

- **Tokenising:** split on whitespace and Ethiopic punctuation (U+1360–U+1368), keep only
  Ethiopic letters and digits.
- **Stop words:** 34 common function words (የ, እና, ነው, ላይ, ውስጥ, …) are dropped.
- **Stemming:** a small dictionary of known forms first, then a syllable-aware stemmer.
  Each fidel is treated as (consonant series, vowel order), so suffixes that fuse with
  the stem's last vowel can be undone (መንገዶች → መንገድ, ቤቱ → ቤት). It strips prefixes
  (የ-, ስለ-, እንደ-, እስከ-, and በ-/ለ-/ከ- only on longer words), possessive and plural
  suffixes, accusative -ን, and the negation frame አል-/አይ- … -ም.
- **Ranking:** term frequencies per document, `idf = log10(1 + N/df)`, TF-IDF vectors and
  cosine similarity. The `+1` was added in the merge: plain `log10(N/df)` is 0 for a term
  that appears in every document, so a lone document could never match. Document vectors
  are kept by position, not by `docId`, so two documents with the same id don't collide.
- **Store:** `DocStore` keeps filed documents (`docId`, `docName`, `ocrText`,
  `termFrequencies`) in one JSON file, `runs/docs.json`. Writes go to a temporary file
  first and are then renamed, so a crash never leaves a half-written store. A corrupt
  file stops the app at start-up rather than being overwritten.

## 6. Application

[`app.py`](../app.py) runs one FastAPI server on `http://127.0.0.1:7860` (uvicorn), with
the Gradio page mounted at `/` and the digitizer's JSON API alongside it:

| Part | What it does |
|---|---|
| Translate tab | Picture → Amharic and English. The OCR text is filed in the `DocStore`, keyed by a hash of the picture's bytes, so the same picture is filed once. |
| Search tab | Ranks the filed pictures against an Amharic query. |
| `GET /health` | `{"status": "ok"}` |
| `POST /api/process-ocr` | Downloads `imageUrl`, reads it with the CRNN, and returns the digitizer's JSON (`docId`, `docName`, `imageUrl`, `ocrText`, `termFrequencies`). Does not write to the store: the caller stores it, as before. |
| `POST /api/search` | Stateless: ranks the `stored_documents` sent with the query. |

- **One process, one lock:** the CRNN and NLLB share the 4 GB GPU, so a lock runs one
  picture at a time across the page and the API. Two servers would load the models twice.
- **Safe downloads:** `public_url()` refuses any host that resolves to a non-public
  address (localhost, private networks, link-local cloud metadata, IPv4-mapped IPv6), and
  `download_image()` follows redirects itself so that every hop is checked; images are
  capped at 20 MB. Known gap: the host is resolved again for the actual request (DNS
  rebinding), which matters only if the API is exposed beyond this machine.
- **CORS is open,** as in the Flask version, so a browser client on another origin keeps
  working.
- `app.py` imports `amtrans` first, so that `HF_HOME` points at `D:\amtrans\hf` before
  any Hugging Face library reads it. Otherwise NLLB would download into the user profile
  on drive C:.

## 7. Hardware constraints that shaped the design

The development machine has a GTX 1650 with 4 GB of memory and about 6 GB free on C:.

- **fp32 training:** fp16 ran 5× slower than fp32 on this GPU (0.31 vs 1.58 TFLOPS).
- **GPU memory cap at 70%** and **batches limited to 16,000 total columns.** Lines vary
  widely in width. Without these limits, the allocator piled up cached blocks past
  4 GB, Windows spilled them into system RAM, and steps took 2–3 s instead of 0.4 s.
- **Width-bucketed batches**, padded to multiples of 64 columns, so the allocator sees
  few distinct shapes and reuses memory.
- **All data on D:**, configured in one place (`amtrans/__init__.py`).
