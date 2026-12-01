"""Train the CRNN line reader on splits/train.tsv; report CER per kind on splits/test.tsv.

5% of the real (non-synthetic) train lines are held out as validation for picking the
best checkpoint, so the test set is only ever used for the final numbers.

    python -m scripts.train_ocr                      # train
    python -m scripts.train_ocr --eval runs/ocr_best.pt   # test-set CER only
"""
import argparse
import random
import time
from collections import defaultdict

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from amtrans import DATA, RUNS, read_tsv
from amtrans.ocr import CRNN, H, MAX_W, Charset, crop_to_ink, levenshtein, load_line


class Lines(Dataset):
    def __init__(self, rows, charset, train):
        self.rows, self.charset, self.train = rows, charset, train
        # widths exactly as load_line will produce them (crop, then scale to H), for batching
        self.widths = []
        for path, _, _ in rows:
            with Image.open(DATA / path) as im:
                im = crop_to_ink(im.convert("L"))
                self.widths.append(min(MAX_W, max(8, round(im.width * H / im.height))))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, text, kind = self.rows[i]
        stretch = random.uniform(0.85, 1.15) if self.train else 1.0
        return load_line(DATA / path, stretch), self.charset.encode(text), i


def collate(batch):
    imgs, labels, idx = zip(*batch)
    # pad with white; width rounded up to a multiple of 64 so the GPU allocator sees
    # few distinct shapes and reuses its cached blocks instead of piling up new ones
    w = -(-max(im.shape[-1] for im in imgs) // 64) * 64
    x = torch.ones(len(imgs), 1, H, w)
    for k, im in enumerate(imgs):
        x[k, :, :, :im.shape[-1]] = im
    return x, labels, idx


def width_batches(widths, batch, shuffle, budget=16000):
    """Batches of similar width (less padding), at most `batch` lines and at most
    `budget` total columns, so wide lines come in smaller batches. 16k columns fits
    the 2.8 GB cap in fp32 (~0.4 s/step on the GTX 1650); 24k runs out of memory.
    Order shuffled each epoch."""
    order = list(range(len(widths)))
    if shuffle:
        random.shuffle(order)
    chunk = batch * 50
    batches = []
    for s in range(0, len(order), chunk):
        cur = []
        for i in sorted(order[s:s + chunk], key=widths.__getitem__):   # ascending: i is the widest so far
            if cur and (len(cur) == batch or (len(cur) + 1) * widths[i] * 1.15 > budget):  # 1.15 = max stretch
                batches.append(cur)
                cur = []
            cur.append(i)
        batches.append(cur)
    if shuffle:
        random.shuffle(batches)
    return batches


def loader(ds, batch, shuffle, workers):
    return DataLoader(ds, batch_sampler=width_batches(ds.widths, batch, shuffle),
                      collate_fn=collate, num_workers=workers, persistent_workers=False)


@torch.inference_mode()
def evaluate(model, ds, device, workers, show=0):
    """CER per kind and overall (character edits / reference characters)."""
    model.eval()
    edits, chars = defaultdict(int), defaultdict(int)
    shown = 0
    for x, _, idx in loader(ds, 16, False, workers):
        pred = model(x.to(device)).argmax(-1).cpu()
        for p, i in zip(pred, idx):
            _, ref, kind = ds.rows[i]
            hyp = ds.charset.decode(p.tolist())
            e = levenshtein(hyp, ref)
            for k in (kind, "all"):
                edits[k] += e
                chars[k] += len(ref)
            if shown < show and e:
                print(f"  [{kind}] ref: {ref}\n  [{kind}] got: {hyp}")
                shown += 1
    model.train()
    return {k: edits[k] / max(1, chars[k]) for k in chars}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval", metavar="CKPT", help="only report test CER for this checkpoint")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Hard cap: past this the allocator frees its cache and retries instead of growing.
        # Without it, varying line widths pile up cached blocks past 4 GB, Windows spills
        # them into system RAM (and the C: page file), and steps get ~6x slower.
        # Training is fp32 on purpose: fp16 runs 5x slower than fp32 on the GTX 1650.
        torch.cuda.set_per_process_memory_fraction(0.7)
    random.seed(0)
    torch.manual_seed(0)

    if args.eval:
        state = torch.load(args.eval, map_location=device)
        charset = Charset(state["chars"])
        model = CRNN(len(charset.chars)).to(device)
        model.load_state_dict(state["model"])
        test = Lines(read_tsv(DATA / "splits" / "test.tsv"), charset, False)
        print("test CER:", evaluate(model, test, device, args.workers, show=10))
        return

    charset = Charset((DATA / "splits" / "charset.txt").read_text(encoding="utf-8"))
    rows = read_tsv(DATA / "splits" / "train.tsv")
    real = [r for r in rows if r[2] != "synth"]
    random.shuffle(real)
    val_rows = real[: max(20, len(real) // 20)]
    held = {r[0] for r in val_rows}
    train = Lines([r for r in rows if r[0] not in held], charset, True)
    val = Lines(val_rows, charset, False)
    test = Lines(read_tsv(DATA / "splits" / "test.tsv"), charset, False)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  chars {len(charset.chars)}  device {device}")

    model = CRNN(len(charset.chars)).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    # batch count varies a little per epoch with shuffling; 5% headroom so OneCycle never overruns
    per_epoch = len(width_batches(train.widths, args.batch, False))
    steps = int(args.epochs * per_epoch * 1.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0, total, n = time.time(), 0.0, 0
        for x, labels, _ in loader(train, args.batch, True, args.workers):
            opt.zero_grad(set_to_none=True)
            try:
                logp = model(x.to(device)).log_softmax(-1).transpose(0, 1)   # (T, B, C) for CTC
                targets = torch.tensor([c for l in labels for c in l], dtype=torch.long)
                loss = ctc(logp, targets, torch.full((len(labels),), logp.shape[0], dtype=torch.long),
                           torch.tensor([len(l) for l in labels], dtype=torch.long))
                loss.backward()
            except torch.OutOfMemoryError:   # one oversized batch shouldn't kill hours of training
                print(f"  skipped batch {tuple(x.shape)}: out of GPU memory")
                logp = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                sched.step()
                continue
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
            if n % 500 == 0:
                gpu = torch.cuda.max_memory_reserved() / 2**30 if device == "cuda" else 0
                print(f"  step {n}/{per_epoch}  loss {total / n:.3f}  {time.time() - t0:.0f}s  gpu peak {gpu:.2f} GB")
        cer = evaluate(model, val, device, args.workers)
        print(f"epoch {epoch}: loss {total / n:.3f}  val CER {cer['all']:.2%}  ({time.time() - t0:.0f}s)")
        state = {"model": model.state_dict(), "chars": charset.chars, "epoch": epoch, "val_cer": cer["all"]}
        torch.save(state, RUNS / "ocr_last.pt")
        if cer["all"] < best:
            best = cer["all"]
            torch.save(state, RUNS / "ocr_best.pt")

    model.load_state_dict(torch.load(RUNS / "ocr_best.pt", map_location=device)["model"])
    print("test CER (best checkpoint):", evaluate(model, test, device, args.workers, show=10))


if __name__ == "__main__":
    main()
