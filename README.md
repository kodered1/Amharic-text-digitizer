# Amharic Picture Translator

A local application that takes a picture of Amharic text (a screenshot, a scanned or
typed page, a phone photo, or handwriting) and returns the Amharic text and an English
translation, and keeps every picture it reads searchable.

It chains four parts:

1. **Line segmentation** (OpenCV): finds and straightens each line of text in the picture.
2. **Optical character recognition** (a CRNN trained from scratch for this project):
   reads each line image into Ethiopic characters.
3. **Machine translation** (Meta's NLLB-200, distilled 600M, used as released):
   translates the recognised Amharic sentences into English.
4. **Search** (from the Amharic text digitizer): an Amharic stemmer and TF-IDF ranking
   over the recognised text, on the page's Search tab and through a JSON API.

Everything runs offline on one consumer laptop (GTX 1650, 4 GB).

This repository merges two projects: the picture translator above and the
[Amharic text digitizer](https://github.com/kodered1/Amharic-text-digitizer/tree/3cc03d3)
(Tesseract OCR with layout analysis, Amharic stemming, TF-IDF search, Flask API). The
digitizer's search and API now run on top of the CRNN; its layout analysis is in
`amtrans/layout.py` as the front end that splits pages into text blocks, and its Tesseract OCR is kept as the
evaluation baseline.

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Reproducing the results](#reproducing-the-results)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Licences and credits](#licences-and-credits)
- Detailed documentation:
  - [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the segmentation algorithm, the CRNN and the translation step
  - [docs/DATA_AND_TRAINING.md](docs/DATA_AND_TRAINING.md): datasets, leakage prevention, training setup
  - [docs/EVALUATION.md](docs/EVALUATION.md): metrics, full results, error analysis and the label audit

---

## Results at a glance

All OCR figures are on a 500-line held-out test set that was never used for training
or model selection. CER (character error rate) is the number of character edits
needed to turn the output into the reference, divided by the reference length.

| Text type | Test lines | CER, original labels | CER, corrected labels¹ | Lines read perfectly | Target |
|---|---|---|---|---|---|
| Screenshots | 100 | **0.20%** | 0.20% | 93% | under 3% ✅ |
| Typed / printed | 300 | **3.40%** | **0.13%** | 91% (94% corrected) | under 5% ✅ |
| Handwritten | 100 | **24.75%** | 24.75% | 0% | under 20% ❌ |
| **All** | 500 | **6.25%** | **3.99%** | 73% | |

¹ A manual audit found that all 10 typed test lines with CER above 25% are
labelling faults in the source dataset, not recognition errors: 7 have labels shifted
by one line, and 3 images contain no text. See
[docs/EVALUATION.md](docs/EVALUATION.md#3-label-audit).

Other measured results:

| Measure | Value |
|---|---|
| Word error rate (all, original labels) | 13.26% |
| CER through the full app pipeline (layout front end + line segmentation) | 6.25%; 6.17% with line segmentation alone (`LAYOUT = False`) |
| Translation quality, NLLB-200 on HornMT (2,030 news sentences) | BLEU 27.0, chrF 57.0 |
| OCR speed | ~191 ms per line on CPU; about 6 s per full picture in the app, including translation |
| Model size | 8.6 M parameters, 395-character vocabulary |
| Tesseract baseline on the same 500 lines (`scripts.eval_tesseract`) | 27.94% CER with the digitizer's Tesseract pipeline, 19.38% with plain Tesseract `--psm 7`; handwriting 91% / 87% |
| Layout front end (`scripts.eval_pipeline --layout`) | 6.25% CER: 0.08 points worse on the test lines (two handwritten lines split), but on in the app because it reads multi-column and real documents far more completely; see [Limitations](#limitations) |

An interactive scorecard with every metric, charts and the hardest lines is published
at <https://claude.ai/artifact/As5gEVE1WK7KJzxhCGHGcx> (private until shared).

---

## Quick start

Requirements: Windows 10/11, Python 3.14 (3.12 also works), an NVIDIA GPU with CUDA 12.8
is recommended but not required. About 10 GB of free disk space for the virtual
environment, models and data.

Data, models and the virtual environment live on `D:\amtrans` by default, because
drive C: on the development machine was nearly full. Set `AMTRANS_DATA` to use another
location (the folder that holds `data\`; `runs\` and `hf\` sit beside it).

```powershell
py -3.14 -m venv D:\amtrans\.venv
D:\amtrans\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\amtrans\pip-cache"
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m scripts.check          # smoke test: prints "all checks passed"
python app.py                    # then open http://127.0.0.1:7860
```

Running the app needs the trained checkpoint at `D:\amtrans\runs\ocr_best.pt`.
On first start the app downloads NLLB-200 (about 2.5 GB) into `D:\amtrans\hf`; after
that, startup takes about 2 minutes while the models load.

**Using it:** on the **Translate** tab, drop a picture onto the page and press Submit.
The left box shows the recognised Amharic, line by line, and the right box shows the
English translation. Every picture read this way is filed in `D:\amtrans\runs\docs.json`
(the same picture twice is filed once), and the **Search** tab ranks those pictures
against an Amharic query. Example pictures are in [`samples/`](samples/), and
screenshots of the app working on them are in [`screenshots/`](screenshots/).

**JSON API** (same requests and responses as the digitizer's Flask API, now on port 7860):

| Route | Request | Response |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` |
| `POST /api/process-ocr` | `{"docId", "docName", "imageUrl"}` | `{"docId", "docName", "imageUrl", "ocrText", "termFrequencies"}` |
| `POST /api/search` | `{"query", "stored_documents": [ {"docId", "docName", "ocrText", "termFrequencies"} ]}` | `{"results": [ {"docId", "docName", "similarity", "content"} ]}` |

`imageUrl` must be a public http(s) address: localhost, private networks and link-local
(cloud metadata) addresses are refused, on every redirect too. The API does not write to
`docs.json`; the caller stores the response, as before.

---

## How it works

```mermaid
flowchart LR
    A[Picture] --> B[Crop to page<br/>dark-mode flip<br/>upscale]
    B --> C[Shadow removal<br/>adaptive threshold<br/>deskew ±5°]
    C --> D[Follow each line<br/>across 8 strips<br/>and straighten it]
    D --> E[CRNN reads<br/>each line<br/>CTC decoding]
    E --> F[Rejoin lines<br/>split at ። ፧ ! ?<br/>drop junk]
    F --> G[NLLB-200<br/>Amharic → English]
    G --> H[Amharic text +<br/>English text]
```

| Stage | Code | Summary |
|---|---|---|
| Line segmentation | [`amtrans/pipeline.py`](amtrans/pipeline.py) `split_lines` | Classical OpenCV: page crop, upscaling, shadow correction, adaptive threshold, projection-profile deskew, then line tracking across 8 vertical strips so slanted or curved lines are straightened individually. |
| Recognition | [`amtrans/ocr.py`](amtrans/ocr.py) | CRNN: 7 convolution layers reduce a 48-px-high line to a sequence of feature columns, a 2-layer bidirectional LSTM reads them, and CTC greedy decoding outputs characters. |
| Sentence handling | [`amtrans/translate.py`](amtrans/translate.py) `sentences`, [`pipeline.py`](amtrans/pipeline.py) `looks_amharic` | Lines are rejoined and re-split at Amharic sentence ends. Sentences that are mostly non-Ethiopic (stamps, signatures, OCR junk) are skipped, because NLLB invents fluent English for garbage input. |
| Translation | [`amtrans/translate.py`](amtrans/translate.py) `Translator` | NLLB-200 distilled 600M, beam search 4, output capped at 1.5× input length, repeated 3-grams blocked. Sentences over 80 tokens are cut at clause marks first, because NLLB drops the middle of long inputs. |
| Search | [`amtrans/search.py`](amtrans/search.py) | From the digitizer: tokenising on whitespace and Ethiopic punctuation, Amharic stop words, a small stem dictionary plus a syllable-aware stemmer (prefixes, suffixes with vowel fusion, negation), then TF-IDF (`idf = log10(1 + N/df)`) and cosine similarity. `DocStore` keeps the filed pictures in one JSON file. |
| Layout | [`amtrans/layout.py`](amtrans/layout.py) `text_blocks`, [`pipeline.py`](amtrans/pipeline.py) `cut` | From the digitizer: ruling lines, frames and logos erased, text blocks found and put in reading order by recursive XY-cut, then each block goes through the line segmentation. Switched by `LAYOUT` (on) / `STAMPS` (off) in `pipeline.py`. |
| Interface | [`app.py`](app.py) | One FastAPI server: the Gradio page (Translate and Search tabs) and the JSON API. A lock runs one picture at a time on the shared 4 GB GPU. |

Full detail, including the reasoning behind each design choice, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Repository layout

```
app.py                     Web page and JSON API on one server (entry point)
requirements.txt           Python dependencies (install CUDA torch first)
PLAN.md                    Project plan, phase log and risk register
Report.pdf                 Project report
Dockerfile, .dockerignore  From the digitizer; predates the merge and no longer builds (deployment undecided)
amtrans/                   The application package
  __init__.py              Data paths, TSV helpers; sets the Hugging Face cache location
  pipeline.py              Line segmentation, optional layout front end, junk filter, Pipeline class
  ocr.py                   CRNN model, line preprocessing, CTC decoding, Reader class
  translate.py             Sentence splitting, long-sentence chunking, NLLB Translator
  search.py                Amharic stemmer, TF-IDF search, safe image download, DocStore (digitizer)
  layout.py                Layout analysis and the Tesseract OCR baseline (digitizer)
scripts/                   Data building, training and evaluation (run with python -m scripts.<name>)
  check.py                 Smoke test of the logic pieces
  download_fidel.py        Fetch a subset of the Fidel dataset with HTTP range requests
  fetch_wiki.py            Collect Amharic Wikipedia sentences, split by article
  make_screenshots.py      Render Wikipedia sentences in Edge and capture them as screenshots
  synth_lines.py           Generate 50,000 synthetic training lines in 5 Ethiopic fonts
  build_splits.py          Merge all sources into train/test splits and build the charset
  train_ocr.py             Train the CRNN; --eval reports test CER for a checkpoint
  eval_pipeline.py         Test CER through the app's own line segmentation (--layout, --stamps)
  eval_report.py           Per-line results (JSON) for the evaluation scorecard
  eval_translation.py      BLEU and chrF of NLLB on HornMT
  eval_tesseract.py        Tesseract baseline CER on the same test set
samples/                   Example input pictures
screenshots/               The app working on the samples
docs/                      Detailed documentation
```

Not in the repository (see `.gitignore`): `D:\amtrans\data` (datasets, about 2 GB),
`D:\amtrans\runs` (checkpoints, logs, evaluation output), `D:\amtrans\hf` (NLLB cache)
and `.venv`.

---

## Reproducing the results

Run from the project folder with the virtual environment active. Times are on the
development machine (GTX 1650 4 GB, i5-10500H, 24 GB RAM).

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Smoke test | `python -m scripts.check` | seconds | "all checks passed" |
| 2. Translation baseline | `python -m scripts.eval_translation` | ~52 min (GPU) | BLEU, chrF; `runs\hornmt_pred.txt` |
| 3. Fidel subset | `python -m scripts.download_fidel` | depends on connection | ~2,000 line images |
| 4. Wikipedia text | `python -m scripts.fetch_wiki` | minutes | `data\wiki\train.txt`, `test.txt` |
| 5. Screenshots | `python -m scripts.make_screenshots` | minutes | uses the installed Edge |
| 6. Synthetic lines | `python -m scripts.synth_lines` | not recorded | 50,000 images, ~0.9 GB |
| 7. Splits | `python -m scripts.build_splits` | seconds | `data\splits\train.tsv`, `test.tsv`, `charset.txt` |
| 8. Train OCR | `python -m scripts.train_ocr` | ~8.5 h (15 epochs × ~33 min) | `runs\ocr_best.pt`, `runs\train.log` |
| 9. Test CER | `python -m scripts.train_ocr --eval D:\amtrans\runs\ocr_best.pt` | ~1 min | CER per text type |
| 10. Pipeline CER | `python -m scripts.eval_pipeline` | minutes | CER through the line segmentation |
| 11. Scorecard data | `python -m scripts.eval_report` | ~4 min (CPU) | `runs\eval\*.json` |
| 12. Layout gate | `python -m scripts.eval_pipeline --layout` (and `--layout --stamps`) | minutes | CER with the layout front end |
| 13. Tesseract baseline | `python -m scripts.eval_tesseract` | ~5 min | needs Tesseract 5 + `amh.traineddata` (`TESSDATA_PREFIX`) |

Seeds are fixed (`random.seed(0)`, `torch.manual_seed(0)` in training; fixed seeds in
data generation), so the splits and synthetic data are reproducible. GPU training is
not bit-for-bit deterministic, so expect small differences in the last decimal.

---

## Limitations

- **Handwriting** (24.75% CER) misses its 20% target. Only 400 real handwritten training
  lines were used, against 50,000 synthetic printed ones.
- **The layout front end trades a little accuracy for coverage.** It keeps side-by-side
  text apart and reads real documents far more completely (all of
  `samples/photo_contract_closeup.jpg`, the heading of `samples/test_doc3.jpg`), but it
  narrowly failed the accuracy gate: test CER 6.25% against 6.17%, because it splits two
  handwritten lines. It also adds junk lines from stamps and signatures (most are kept out
  of translation by the sentence filter). It is on by decision; `LAYOUT = False` in
  `amtrans/pipeline.py` goes back to line segmentation alone. Its coloured-stamp removal
  failed outright (64.5% CER: it erases handwriting written in coloured pen) and is off.
- **Inline English** comes out garbled: the CRNN knows only 24 Latin letters. The
  digitizer's Tesseract pipeline recognised English words and dropped them; the CRNN
  cannot tell scripts apart. The sentence filter keeps most of it away from translation.
- **Deployment is undecided.** The app runs locally; the digitizer's Dockerfile (Render)
  predates the merge and no longer builds.
- **Low-resolution pictures** (text under about 12 px tall, e.g.
  `samples/photo_contract.jpg`) are read poorly. The original photo works far better
  than a screenshot of it.
- **Translation** is NLLB used as released. It sometimes drops details, lowercases
  names, says "rupees" for ብር, and maps Ethiopian months to the wrong Western months.
- **Validation set is small** (100 lines), so the per-epoch validation CER used to pick
  the checkpoint is noisy.
- **Label noise in Fidel.** Some typed pages in the source dataset have labels shifted
  by one line. They affect the test figures (corrected above) and very likely part of
  the training data too.
- **Licence:** NLLB-200 is CC-BY-NC, so the system as a whole is for non-commercial use.

## Future work

1. Audit and correct the shifted Fidel labels in the training data, then retrain.
2. Add more real handwritten lines and handwriting-style augmentation (phase 8 in [PLAN.md](PLAN.md)).
3. Fine-tune NLLB on in-domain Amharic–English pairs, for example to fix currency and calendar terms (phase 7).
4. Make the layout front end pass the gate: stop it splitting handwritten lines and drop
   stamp and signature fragments.
5. Use beam search with a character language model instead of greedy CTC decoding.

## Licences and credits

| Component | Licence |
|---|---|
| Fidel dataset ([upanzi/fidel-dataset](https://huggingface.co/datasets/upanzi/fidel-dataset)) | MIT |
| HornMT ([asmelashteka/HornMT](https://github.com/asmelashteka/HornMT)) | CC BY 4.0 |
| NLLB-200 distilled 600M ([facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M)) | CC-BY-NC 4.0 |
| Amharic Wikipedia text | CC BY-SA 4.0 |
| Fonts: Noto Sans/Serif Ethiopic, Abyssinica SIL, Menbere | SIL Open Font License |
| Amharic text digitizer ([kodered1/Amharic-text-digitizer](https://github.com/kodered1/Amharic-text-digitizer)): layout analysis, stemmer, search, API design | by our team member kodered1 |
| PyTorch, OpenCV, Transformers, Gradio, FastAPI, Tesseract (baseline only) | BSD / MIT / Apache 2.0 |
