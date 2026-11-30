"""Amharic -> English with Meta's NLLB-200 distilled 600M (CC-BY-NC: personal use only)."""
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "facebook/nllb-200-distilled-600M"


def sentences(lines):
    """Rejoin OCR's broken lines, then re-split at Amharic sentence ends (። ፧ ! ?)."""
    text = " ".join(" ".join(lines).split())
    return [s.strip() for s in re.split(r"(?<=[።፧!?])\s*", text) if s.strip()]


def chunks(text, length, limit=80):
    """Cut a long sentence into pieces of at most `limit` tokens (by `length`): at ፣ ፤
    and after ሲሆን ("and, while"), else into equal runs of words. NLLB drops the middle
    of long inputs (a 310-token contract sentence lost two thirds)."""
    if length(text) <= limit:
        return [text]
    out, cur = [], ""
    for clause in re.split(r"(?<=[፣፤])\s*|(?<=ሲሆን)\s+", text):
        words, n = clause.split(), -(-length(clause) // limit)
        size = -(-len(words) // n)
        for piece in (" ".join(words[i:i + size]) for i in range(0, len(words), size)):
            if cur and length(cur + " " + piece) > limit:
                out.append(cur)
                cur = piece
            else:
                cur = (cur + " " + piece).strip()
    return out + [cur] if cur else out


class Translator:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(MODEL, src_lang="amh_Ethi")
        # fp32 even on GPU: on the GTX 1650 fp16 measured 3.4x slower, same output (2.7 GB)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float32).to(self.device).eval()
        self.eng = self.tok.convert_tokens_to_ids("eng_Latn")

    @torch.inference_mode()
    def __call__(self, texts, batch=4, beams=4):
        # Batch 4 and output capped at ~1.5x the input: garbled OCR lines otherwise make
        # NLLB ramble to 256 tokens x 8 x 4 beams, which overflows the 4 GB GPU into
        # system RAM and one photo takes minutes instead of seconds.
        parts = [chunks(t, lambda s: len(self.tok(s).input_ids)) for t in texts]
        flat, out = [p for ps in parts for p in ps], []
        for i in range(0, len(flat), batch):
            enc = self.tok(flat[i:i + batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=256).to(self.device)
            gen = self.model.generate(**enc, forced_bos_token_id=self.eng, num_beams=beams,
                                      max_new_tokens=int(enc.input_ids.shape[1] * 1.5) + 10,
                                      no_repeat_ngram_size=3)   # stops "SHARINE SHARINE ..." loops
            out += self.tok.batch_decode(gen, skip_special_tokens=True)
        it = iter(out)
        return [" ".join(next(it) for _ in ps) for ps in parts]
