# Evaluation

All OCR results here are on the **500-line held-out test set** (100 screenshot, 300
typed, 100 handwritten lines), using checkpoint `runs/ocr_best.pt` (epoch 11). The test
set played no part in training or checkpoint selection (see
[DATA_AND_TRAINING.md](DATA_AND_TRAINING.md#2-preventing-leakage-between-train-and-test)).

An interactive version of these results, with charts, is published at
<https://claude.ai/artifact/As5gEVE1WK7KJzxhCGHGcx> (private until shared).

---

## 1. Metrics

| Metric | Definition | Why it is reported |
|---|---|---|
| **CER**: character error rate | Levenshtein edits (substitutions + deletions + insertions) between output and reference, summed over lines, divided by total reference characters. | The standard OCR metric. Summing over lines weights long lines by their length. |
| **WER**: word error rate | The same on whitespace-separated words. | Closer to what a reader experiences: one wrong letter spoils a whole word. |
| **Perfect-line rate** | Share of lines where the output equals the reference exactly. | Easy to interpret: how often no correction is needed. |
| **Consonant CER** | CER after mapping each Ethiopic syllable to its consonant. Each consonant's 7–8 vowel forms share one Unicode block of 8, so `(code point − 0x1200) // 8` identifies the consonant. | Specific to the Ethiopic script. The gap between CER and consonant CER is errors where only the vowel form (for example በ vs ቡ) was wrong. |
| **Edit-type mix** | Substitutions, deletions and insertions as shares of all edits, from a full alignment backtrace. | Distinguishes misreading (substitution) from dropping or hallucinating characters. |
| **Pipeline CER** | CER when each test image first goes through `split_lines` instead of straight to the model (section 5.1 adds the layout front end the app now uses). | Measures what line segmentation costs. |
| **Mis-cut images** | Test images that `split_lines` did not cut into exactly one line. | Direct check of the segmentation step. |
| **Confidence** | Mean softmax probability of the chosen character over output steps. | Tells whether the model knows when it is wrong. |
| **Latency** | Wall-clock time per line. | Practicality on modest hardware. |
| **BLEU / chrF** | Standard machine-translation scores against human references (sacreBLEU). | Translation quality. chrF suits morphologically rich languages better than BLEU. |

**How to reproduce:**

```powershell
python -m scripts.train_ocr --eval D:\amtrans\runs\ocr_best.pt   # CER per type (GPU batch)
python -m scripts.eval_pipeline                                  # CER through split_lines
python -m scripts.eval_pipeline --layout                         # ... with the layout front end (as in the app)
python -m scripts.eval_pipeline --layout --stamps                # ... and coloured-stamp removal
python -m scripts.eval_report                                    # every metric below, per line, as JSON
python -m scripts.eval_translation                               # BLEU and chrF on HornMT
python -m scripts.eval_tesseract                                 # Tesseract baseline (needs Tesseract 5 + amh)
```

`eval_report.py` checks itself: for every line it asserts that the alignment backtrace's
edit counts add up to the Levenshtein distance.

---

## 2. Main results (original labels)

| Text type | Lines | CER | WER | Perfect lines | Consonant CER | Pipeline CER | Mis-cut | Mean confidence | Share of all errors |
|---|---|---|---|---|---|---|---|---|---|
| Screenshots | 100 | 0.20% | 0.86% | 93.0% | 0.14% | 0.24% | 0 | 98.7% | 0.5% |
| Typed | 300 | 3.40% | 4.17% | 91.3% | 3.22% | 3.44% | 3 | 97.1% | 38.0% |
| Handwritten | 100 | 24.75% | 65.50% | 0.0% | 19.59% | 24.03% | 0 | 82.7% | 61.6% |
| **All** | 500 | **6.25%** | **13.26%** | **73.4%** | **5.31%** | **6.17%** | 3 | 94.6% | 100% |

These CPU figures match the GPU evaluation run at the end of training (6.29% overall)
to within rounding.

### Against the project targets

| Text type | Target | Achieved | Met |
|---|---|---|---|
| Screenshots | under 3% | 0.20% | ✅ |
| Typed | under 5% | 3.40% (0.13% with corrected labels) | ✅ |
| Handwritten | under 20% | 24.75% | ❌ |

For reference, published compact models report about 17% CER on Fidel handwriting.

---

## 3. Label audit

All 10 typed test lines with a per-line CER above 25% were inspected by hand, image by
image.

**Finding: all 10 are labelling faults in the Fidel dataset, not recognition errors.**

### 3.1 Labels shifted by one line (7 lines)

In each case the image shows the text that Fidel labels for the *previous* line of the
same page. The model's output was compared with every label on that page:

| Test line | Image | Model confidence | Model output matches the label of | CER against that label |
|---|---|---|---|---|
| 149 | `typed_1841_line_7.png` | 0.98 | `typed_1841_line_6.png` | 0.0% |
| 196 | `typed_1020_line_3.png` | 0.99 | `typed_1020_line_2.png` | 0.0% |
| 289 | `typed_2539_line_2.png` | 0.99 | `typed_2539_line_1.png` | 0.0% |
| 134 | `typed_1514_line_3.png` | 0.99 | `typed_1514_line_2.png` | 1.2% |
| 193 | `typed_2562_line_3.png` | 0.98 | `typed_2562_line_2.png` | 0.0% |
| 85 | `typed_1841_line_2.png` | 0.97 | `typed_1841_line_1.png` | 0.0% |
| 110 | `typed_575_line_6.png` | 0.98 | `typed_575_line_5.png` | 0.0% |

### 3.2 Images with no text (3 lines)

Test lines 63 (`typed_2703_line_1.png`), 286 (`typed_2512_line_1.png`) and 247
(`typed_3316_line_1.png`) contain only a horizontal rule, yet each is labelled with a
full sentence. The model output 2–5 characters at low confidence (0.21–0.29), and the
line segmentation found no text in them. Each is a page's `line_1`, which fits a shift
that starts at the top of the page: the rule took the first label, and every later
label moved down one image.

### 3.3 Corrected scores

With the 7 shifted lines given their correct labels and the 3 empty images removed:

| | CER, original | CER, corrected | Perfect lines, original | Perfect lines, corrected |
|---|---|---|---|---|
| Typed (300 → 297 lines) | 3.40% | **0.13%** | 91.3% | **94.3%** |
| All (500 → 497 lines) | 6.25% | **3.99%** | 73.4% | **75.1%** |

So on clean typed text the recogniser is nearly error-free, much like on screenshots.
Almost all remaining error is in handwriting.

**Implication for training:** the same fault very likely affects part of the 1,200 typed
training lines. Fixing those is the first item of future work.

The audit was done by hand. The corrected figures are not produced by any script in
the repository.

---

## 4. Error analysis

### 4.1 How errors spread across lines

Share of lines in each per-line CER band:

| Text type | Perfect | Under 2% | 2–10% | 10–25% | Over 25% |
|---|---|---|---|---|---|
| Screenshots | 93% | 4% | 3% | 0% | 0% |
| Typed | 91% | 3% | 2% | 0% | 3%¹ |
| Handwritten | 0% | 0% | 12% | 61% | 29% |

¹ These are the 10 mislabelled lines from section 3.

Printed text is either perfect or nearly so. Handwriting errors are spread across every
line rather than concentrated in a few bad ones.

### 4.2 Types of edit

| Text type | Wrong letter (substitution) | Missed letter (deletion) | Extra letter (insertion) |
|---|---|---|---|
| Screenshots | 50% | 20% | 30% |
| Typed | 46% | 40% | 15% |
| Handwritten | 73% | 20% | 7% |
| All | 63% | 27% | 10% |

Handwriting errors are mostly misreadings. The high deletion share for typed text comes
from the mislabelled lines, where long references face short or different outputs.

### 4.3 Most frequent letter confusions

Of 1,352 substitutions, **19.6% keep the right consonant but pick the wrong vowel
form**. The 10 most frequent pairs:

| Should be | Read as | Times | Type | Mostly in |
|---|---|---|---|---|
| እ | አ | 13 | vowel form | handwriting |
| ሰ | ስ | 12 | vowel form | handwriting |
| አ | እ | 9 | vowel form | handwriting |
| ለ | ላ | 9 | vowel form | handwriting |
| ደ | ይ | 8 | different letter | handwriting |
| ሱ | ሉ | 6 | different letter | handwriting |
| ስ | ሰ | 6 | vowel form | handwriting |
| (space) | ን | 5 | different letter | typed |
| ን | ገ | 5 | different letter | handwriting |
| ባ | ገ | 5 | different letter | handwriting |

Vowel forms in Ethiopic differ by small marks (a short stroke or a ring added to the
base letter), which is exactly what handwriting blurs. Confusions are spread thinly:
the most common pair is under 1% of all substitutions, so no single fix removes most
errors.

### 4.4 Confidence calibration

Lines grouped by mean character confidence:

| Confidence | Lines | Read perfectly | CER | Mostly |
|---|---|---|---|---|
| Under 80% | 30 | 0% | 47.41% | handwriting (27) |
| 80–90% | 59 | 0% | 21.82% | handwriting (59) |
| 90–95% | 16 | 13% | 11.76% | handwriting (13) |
| 95–98% | 172 | 92% | 1.18% | typed (155) |
| 98–99% | 166 | 91% | 2.58% | typed (120) |
| 99% and up | 57 | 98% | 3.06% | screenshots (37) |

Confidence is a usable signal. Below 90%, no line was perfect, so the app could flag
those lines for the user to check. Errors above 95% confidence add up to 562 character
edits, and 520 of them come from the 7 shifted-label lines, where the model was in
fact right. That is why CER rises slightly in the top two bands.

### 4.5 Line length

| Reference length | Lines | CER |
|---|---|---|
| 1–20 characters | 19 | 38.50% |
| 21–40 | 49 | 3.61% |
| 41–60 | 100 | 17.59% |
| 61–80 | 70 | 7.41% |
| 81+ | 262 | 3.27% |

Length is not the cause by itself. In the 1–20 band, 78 of the 87 edits come from test
line 149 (a one-word label for a full line, 1,300% CER on that line). The 41–60 band is
68% handwritten lines. Long typed lines are read well, so the 3000-px width limit does not
hurt in practice.

---

## 5. Line segmentation

Feeding each test image through the app's `split_lines` before recognition gives 6.17%
CER, against 6.25% for the model alone, so segmentation costs nothing measurable. Only 3
of 500 images were not cut into exactly one line, and those are the 3 empty images from
section 3.2, where finding no line is the correct result. On handwriting, CER is
slightly lower through segmentation (24.03% vs 24.75%). The straightening step may
correct some slant, but with 100 lines the difference is within noise.

Real-photo behaviour is shown in [`screenshots/`](../screenshots/): the close-up phone
photo of a contract is read almost entirely correctly. The low-resolution version
(589 px wide, about 10 px text) is not.

### 5.1 Layout front end

The merge added the digitizer's layout analysis in front of `split_lines` (see
[ARCHITECTURE.md](ARCHITECTURE.md#11-layout-front-end)). It was given a gate before it
could go into the app: test CER must not get worse, and the sample documents must read
better side by side.

| Cutting | Screenshots | Typed | Handwritten | All | Images not cut into exactly 1 line |
|---|---|---|---|---|---|
| `split_lines` only | 0.24% | 3.44% | 24.03% | 6.17% | 3 |
| Layout front end + `split_lines` (**the app**) | 0.22% | 3.44% | 24.53% | 6.25% | 6 |
| ... + coloured-stamp removal | 11.92% | 3.44% | 388.27% | 64.51% | 70 |

- **Stamp removal failed outright.** It treats handwriting in coloured pen as a stamp
  and erases most of it: handwritten lines come back as fragments, and the CER above
  100% counts the junk inserted. It also fired on all 100 screenshots (anti-aliased text
  has coloured fringes), and it did not fire on any of the sample photos, including the
  stamped `samples/test_doc3.jpg`. It is off.
- **Layout failed narrowly on the test set:** +0.08 points overall, all from handwriting,
  where two lines were split into pieces. Screenshots improved slightly; typed lines were
  unchanged.
- **On real documents it reads far more.** On `samples/photo_contract_closeup.jpg` it
  reads the whole page, including the obligations section that `split_lines` alone
  skipped. On `samples/test_doc3.jpg` it recovers the heading, the subject line and the
  first lines of the body. The cost is more junk lines from stamps, signatures and
  footers: 26 of 61 lines on `test_doc3.jpg` fail the `looks_amharic` filter, against 6
  of 31 without layout. The filter keeps them out of translation, but they reach search.
- A synthetic two-column page (`scripts/check.py`) comes out as 6 lines with layout and
  as 3 merged lines without.

**Decision:** layout is on in the app despite missing the gate, for its coverage of real
and multi-column documents; stamp removal is off. The single-line test set cannot show
layout's benefit, since every test image holds one line. No full-page set with reference
text exists yet, so the coverage gain is judged by reading, not measured.

## 6. Speed

| Step | Time per line | Hardware |
|---|---|---|
| Recognition only | 191 ms on average | CPU (measured while the GPU held the running app) |
| Segmentation + recognition | 248 ms on average | CPU |
| Full picture in the app, including translation | about 6 s | GPU |
| App start-up (loading both models) | about 2 min | |

These figures predate the layout front end, whose extra time per picture was not
measured separately. Through the merged app's API, `samples/test_doc3.jpg` (OCR only, no
translation, including the download) took about 10 s.

## 7. Translation

NLLB-200 distilled 600M, used as released, on HornMT's 2,030 Amharic–English news
sentences (`scripts/eval_translation.py`, about 52 minutes on the GPU):

| Metric | Score |
|---|---|
| BLEU | 27.0 |
| chrF | 57.0 |

Observed failure modes: dropped details in long sentences (handled by chunking, see
[ARCHITECTURE.md](ARCHITECTURE.md#4-translation)), lowercased names, "rupees" for ብር
(birr), and Ethiopian months mapped to the wrong Western months (ሀምሌ, Hamle, given as
"May" or "July"). Fine-tuning on in-domain pairs is planned as future work.

Translation quality was measured on clean human text. The end-to-end quality on OCR
output was not measured separately. For printed text it should be close, given the
very low CER.

---

## 8. Baseline: Tesseract

The digitizer read pictures with Tesseract 5 (`amh` LSTM model) behind its own layout and
cleaning pipeline. Both its pipeline and plain Tesseract were run on the same 500 test
lines (`scripts/eval_tesseract.py`):

| System | Screenshots | Typed | Handwritten | All | Time per line |
|---|---|---|---|---|---|
| CRNN through `split_lines` | 0.24% | 3.44% | 24.03% | **6.17%** | 0.19 s |
| Digitizer pipeline (Tesseract `amh+eng`, layout, filters) | 37.31% | 11.92% | 91.01% | 27.94% | 0.44 s |
| Plain Tesseract `amh`, `--psm 7` | 5.04% | 7.41% | 86.66% | 19.38% | 0.14 s |

- **The CRNN wins on every text type,** and Tesseract's Amharic model is nearly unusable
  on handwriting. This is the case for training our own recogniser.
- **The digitizer pipeline scores below plain Tesseract** on the same images. Turning
  its steps off one at a time on the screenshots: stamp removal cost the most (37.3% →
  24.2% without it), then the confidence filters (→ 23.0%), then `amh+eng` instead of
  `amh` (→ 21.2%). Deskew and block segmentation made no difference on single lines. The
  remaining gap to plain Tesseract (5.0%) was not traced further. The pipeline also
  returned nothing at all for 48 of the 500 lines.
- Tesseract writes `፡፡` where the labels use `።`, which costs it a little CER that is
  not a misreading.
- These runs use single-line test images, which suit the CRNN's training data. The
  digitizer pipeline was built for full pages.

## 9. Search

The stemmer and TF-IDF ranking come from the digitizer and were not evaluated for
retrieval quality: there is no set of queries with relevance judgments. Checks in
`scripts/check.py` cover only correctness (a lone document is found, duplicate ids don't
collide, a term in every document still counts). OCR errors reach the index, so a word
the CRNN misreads cannot be found under its correct spelling.

---

## 10. Threats to validity

- **Small test sets per type:** 100 screenshot and 100 handwritten lines. One line is 1%
  of the perfect-line rate.
- **Small validation set** (100 lines): checkpoint selection is noisy.
- **Label noise:** shown in section 3 for the test set. The training set was not audited.
- **Screenshot test lines come from Wikipedia rendered in the same five fonts used for
  training.** Unseen fonts or real-world screenshots (app UIs, social media) may score
  lower.
- **The CPU timings were taken while the app occupied the GPU**, so they are an upper
  bound for this machine.
- **No full-page test set.** The layout front end's benefit on real documents was judged
  by reading four sample pictures, not measured against reference text.
- **Search quality is unmeasured** (section 9).
