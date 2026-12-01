# Amharic picture translator: plan

Goal: a local app that takes a picture of Amharic text (printed pages and screenshots
first, handwriting later) and returns the Amharic text and an English translation.

Rebuilt on 2026-11-24 on the training PC (GTX 1650 4 GB, i5-10500H, 24 GB RAM) from
the earlier planning session's summary; the original files never reached this PC.

## 1. Pipeline

picture → OpenCV cuts text lines (`amtrans/pipeline.py`) → our CRNN reads each line
(`amtrans/ocr.py`) → lines rejoined and re-split at ። ፧ ! ? → NLLB-200 translates
(`amtrans/translate.py`) → Gradio page (`app.py`).

- **OCR model:** CRNN (CNN + 2-layer BiLSTM, about 8M params, CTC loss). Lines are
  scaled to 48 px high. Trained in **fp32**: fp16 measured 5× slower than fp32 on
  the GTX 1650 (0.31 vs 1.58 TFLOPS). GPU memory is capped at 70% and batches at
  16,000 columns. Without that, varying line widths pile up cached blocks past 4 GB,
  Windows spills them into RAM and the C: page file, and steps take 2–3 s instead of 0.4 s.
- **Translation:** `facebook/nllb-200-distilled-600M`, used as-is at first. Its license
  is CC-BY-NC, so personal and non-commercial use only.

## 2. Data

Everything lives on **D:\amtrans** (C: has about 6 GB free): `data\`, `runs\`, `.venv\`,
and `hf\` (Hugging Face model cache, set automatically in `amtrans/__init__.py`).
Set `AMTRANS_DATA` to move it. For pip, set `$env:PIP_CACHE_DIR = "D:\amtrans\pip-cache"`
first so the 3 GB torch wheel doesn't cache on C:.

| Source | Train | Test | Script |
|---|---|---|---|
| Fidel typed lines (MIT, [upanzi/fidel-dataset](https://huggingface.co/datasets/upanzi/fidel-dataset)) | 1,200 | 300 | `download_fidel.py` |
| Fidel handwritten lines | 400 | 100 | `download_fidel.py` |
| Screenshots: Amharic Wikipedia sentences rendered in Edge | 400 | 100 | `fetch_wiki.py`, `make_screenshots.py` |
| Synthetic lines, 5 Ethiopic fonts, PIL | 50,000 | 0 | `synth_lines.py` |
| **Total** | **52,000** | **500** | `build_splits.py` |

Translation scoring: [HornMT](https://github.com/asmelashteka/HornMT), 2,030 professionally
translated Amharic–English news sentences (CC BY 4.0).

**No leakage:**
- Fidel's own train and test splits share documents: `typed_3777` is in test and
  `hand_3777` is in train, with the same text. So both label files are pooled and
  re-split 80/20 by document, and handwriting is also split 80/20 by writer. A
  handwritten line whose document and writer fall on opposite sides is dropped.
- Wikipedia goes 80/20 by article.
- Synthetic text comes only from train-side Fidel documents and train-side articles.
- The best checkpoint is picked on a validation set: 5% of the real train lines.
  The test set is used only for the final numbers.

## 3. Commands (PowerShell, from this folder)

```powershell
py -3.14 -m venv D:\amtrans\.venv
D:\amtrans\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\amtrans\pip-cache"
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m scripts.check                 # logic smoke test
python -m scripts.eval_translation      # phase 3: NLLB baseline on HornMT
python -m scripts.download_fidel        # phase 2: ~2,000 images via range requests
python -m scripts.fetch_wiki
python -m scripts.make_screenshots      # uses installed Edge, no browser download
python -m scripts.synth_lines           # 50k lines, ~1 GB
python -m scripts.build_splits
python -m scripts.train_ocr             # phase 5
python -m scripts.train_ocr --eval D:\amtrans\runs\ocr_best.pt
python app.py                           # phase 6: http://127.0.0.1:7860
```

## 4. Phases

| # | Phase | Status |
|---|---|---|
| 0 | Plan and all code | ✅ Written; logic smoke-tested, data scripts not yet run |
| 1 | venv and CUDA torch on D: | ✅ torch 2.11 + CUDA 12.8 sees the GTX 1650; `scripts.check` passes |
| 2 | Download and build dataset | ✅ 52,000 train / 500 test; 395-char set; only `…` in test is unseen |
| 3 | NLLB baseline on HornMT | ✅ BLEU 27.0, chrF 57.0 (2,030 sentences, 52 min on GPU) |
| 4 | Synthetic lines | ✅ 50,000 lines, 0.9 GB |
| 5 | Train OCR | ✅ 2026-11-25, 15 epochs × ~33 min. Best val CER 2.88% (epoch 11, `runs\ocr_best.pt`). **Test CER: screen 0.14%, typed 3.40%, hand 25.1%, all 6.29%.** Python crashed on exit (0xC0000409) after saving everything; harmless. Log: `D:\amtrans\runs\train.log` |
| 6 | Pipeline and app | ✅ Runs at http://127.0.0.1:7860. `samples\wiki_page.png` (5 held-out lines): OCR exact, about 6 s per picture. Startup takes about 2 min to load the models. NLLB now runs fp32 (3.4× faster than fp16 on this GPU) |
| 7 | Improve: more Fidel lines, fine-tune NLLB on in-domain pairs if chrF is weak | Later |
| 8 | Handwriting focus | Later |
| 9 | Merge with the Tesseract digitizer (kodered1) | ✅ 2026-12-01, branch `merge`. Their search and JSON API run on the CRNN on one server (:7860); search bugs fixed (idf, duplicate ids, URL download to private addresses); Search tab with `runs\docs.json`. Their layout front end is on by decision although it narrowly failed the gate: test CER 6.25% vs 6.17% (`eval_pipeline --layout`), but far more complete reading of real documents; stamp removal 64.5%, off. Tesseract baseline 27.9% / 19.4% (`eval_tesseract`). Deployment undecided |

## 5. Targets (test CER = character edits / reference characters)

- Screenshots: under 3%
- Typed: under 5%
- Handwritten: under 20%. Published compact models report about 17% on Fidel handwriting.
- Translation: record the HornMT BLEU and chrF baseline first, then decide on phase 7.

## 6. Risks

- **First run:** none of the scripts has run yet, so expect small fixes.
- **Label noise:** Fidel labels may contain errors. Spot-check about 50 test lines
  before trusting the CER.
- **Long lines:** lines wider than 3,000 px are squashed. Watch the typed CER.
  Fidel images are full page width (2480 px) with wide margins; `crop_to_ink` in
  `amtrans/ocr.py` trims them first. Without it, handwriting would be only about 15 px tall.
- **NLLB output:** it sometimes drops details and lowercases names ("sekuba conate").
  It drops the middle of long inputs, so `chunks` in `amtrans/translate.py` cuts sentences
  over 80 tokens at ፣ ፤ and after ሲሆን before translating. It still says "rupees" for
  ብር and maps Ethiopian months to wrong Western ones (ሀምሌ → "May"/"July").
- **Layout:** `split_lines` crops to the page, upscales, corrects shadows, deskews, then
  follows each line across 8 vertical strips and straightens it, so slanted and curled
  phone photos work (`samples\photo_contract_closeup.jpg`: nearly every line right).
  Test CER through the cutter (`scripts.eval_pipeline`): screen 0.24%, typed 3.44%,
  hand 24.0%. Still single-column only. Very low-res pictures (`samples\photo_contract.jpg`,
  589 px wide, ~10 px text) stay poor; ask for the original photo, not a screenshot of it.
- **Python 3.14:** the only Python installed here. If a package has no 3.14 wheel,
  install Python 3.12 and rebuild the venv.
