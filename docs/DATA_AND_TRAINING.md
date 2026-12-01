# Data and training

## 1. Datasets

| Source | Kind label | Train lines | Test lines | Licence | Script |
|---|---|---|---|---|---|
| [Fidel](https://huggingface.co/datasets/upanzi/fidel-dataset), typed pages | `typed` | 1,200 | 300 | MIT | `download_fidel.py` |
| Fidel, handwritten pages | `hand` | 400 | 100 | MIT | `download_fidel.py` |
| Amharic Wikipedia sentences rendered in Edge and captured | `screen` | 400 | 100 | CC BY-SA 4.0 | `fetch_wiki.py`, `make_screenshots.py` |
| Synthetic lines rendered with PIL | `synth` | 50,000 | 0 | n/a | `synth_lines.py` |
| **Total** | | **52,000** | **500** | | `build_splits.py` |

Translation is scored separately on [HornMT](https://github.com/asmelashteka/HornMT):
2,030 professionally translated Amharic–English news sentences (CC BY 4.0).

### 1.1 Fidel

Fidel is a public dataset of Amharic line images with transcriptions, from typed and
handwritten documents. The full dataset is 13.5 GB of zip archives.
`download_fidel.py` uses HTTP range requests (`remotezip`) to pull only the chosen
images out of the remote zips, so the archives are never downloaded whole.

### 1.2 Screenshots

`fetch_wiki.py` collects sentences from random Amharic Wikipedia articles.
`make_screenshots.py` renders them in the installed Microsoft Edge (through Playwright,
so no separate browser download) in five typefaces: Ebrima, Noto Sans Ethiopic, Noto
Serif Ethiopic, Abyssinica SIL and Menbere. It then captures each line as a screenshot.

### 1.3 Synthetic lines

`synth_lines.py` renders 50,000 lines with PIL in the same five fonts. Text comes only
from train-side Fidel documents and train-side Wikipedia articles. Each line gets random,
light degradation:

| Degradation | Probability | Range |
|---|---|---|
| Ink and paper grey levels | always | ink 0–70, paper 190–255 |
| Padding | always | 2–12 px |
| Rotation | 50% | ±1.5° |
| Gaussian blur | 30% | radius 0.3–1.0 |
| Horizontal stretch | always | 0.85–1.15× |
| Gaussian noise | 50% | σ 3–15 |

Ethiopic syllables are precomposed code points, so PIL renders them correctly without a
complex text-shaping engine.

## 2. Preventing leakage between train and test

A test score means something only if no test text, document or writer was seen in
training.

- **Fidel's own split leaks.** Its train and test sets share documents: for example
  `typed_3777` is in test and `hand_3777` is in train, with the same text. So both of
  Fidel's label files are pooled and re-split **80/20 by document number** (the number
  in `typed_3642_line_6.png`).
- **Handwriting is also split 80/20 by writer.** A handwritten line is kept only if its
  document *and* its writer fall on the same side. Otherwise it is dropped.
- **Wikipedia is split 80/20 by article**, so no test sentence shares an article with
  training text.
- **Synthetic text** comes only from train-side documents and articles, and synthetic
  lines are never in the test set.
- **Model selection** uses a validation set of 5% of the real training lines (100 lines),
  held out from training. The test set is used only once, for the final numbers.
- **The character set** is built from training text only. Only one test character (`…`)
  never appears in training.

The merged splits are written by `build_splits.py` to `data/splits/train.tsv` and
`data/splits/test.tsv`, as rows of `image path <TAB> text <TAB> kind`.

## 3. Training

**Script:** [`scripts/train_ocr.py`](../scripts/train_ocr.py)

| Setting | Value |
|---|---|
| Training lines | 51,900 (52,000 minus 100 validation) |
| Validation lines | 100 real lines (5% of the non-synthetic training lines) |
| Epochs | 15 |
| Optimiser | AdamW, weight decay 1e-4 |
| Learning rate | OneCycle schedule, peak 1e-3, 10% warm-up |
| Loss | CTC, blank = 0, `zero_infinity=True` |
| Batch | up to 16 lines and at most 16,000 total columns, grouped by similar width |
| Gradient clipping | norm 5.0 |
| Augmentation | random horizontal stretch 0.85–1.15× on every training line |
| Precision | fp32 (fp16 is 5× slower on the GTX 1650) |
| GPU memory | capped at 70% of 4 GB; peak use 2.78 GB |
| Seeds | `random.seed(0)`, `torch.manual_seed(0)` |
| Checkpoints | `runs/ocr_last.pt` each epoch, `runs/ocr_best.pt` at the lowest validation CER |
| Time | about 33 minutes per epoch, 8.5 hours in total |

An out-of-memory error on one unusually wide batch skips that batch instead of ending
the run.

### 3.1 Training curve

From `runs/train.log`:

| Epoch | Train loss | Validation CER |
|---|---|---|
| 1 | 1.655 | 7.41% |
| 2 | 0.077 | 7.38% |
| 3 | 0.060 | 4.94% |
| 4 | 0.051 | 4.18% |
| 5 | 0.047 | 4.27% |
| 6 | 0.037 | 3.80% |
| 7 | 0.036 | 3.50% |
| 8 | 0.030 | 3.22% |
| 9 | 0.032 | 3.10% |
| 10 | 0.028 | 3.44% |
| **11** | **0.020** | **2.88%** ← saved as `ocr_best.pt` |
| 12 | 0.019 | 2.98% |
| 13 | 0.017 | 3.01% |
| 14 | 0.015 | 3.05% |
| 15 | 0.012 | 2.88% |

Validation CER levels off at about 3% from epoch 8, while training loss keeps falling.
With only 100 validation lines, differences of a few tenths of a percent are within
noise.

## 4. Known data-quality issue

A manual audit of the test set found that some Fidel typed pages have their labels
**shifted by one line**: the image `line_N` shows the text labelled `line_N−1`, and a
page's `line_1` image may contain only a horizontal rule. Details and corrected scores
are in [EVALUATION.md](EVALUATION.md#3-label-audit). The same shift very likely affects
some of the 1,200 typed training lines, which teaches the model wrong pairs. Finding
and fixing those lines is the first item of future work.
