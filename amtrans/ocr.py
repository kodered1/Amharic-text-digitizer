"""Line OCR: a CRNN (CNN + BiLSTM, ~8M params) trained with CTC loss."""
import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

H = 48            # every line image is scaled to this height
MAX_W = 3000      # wider lines are squashed to this width
# ponytail: squashing very long lines hurts accuracy; split them in the pipeline if it shows up


def load_line(img, stretch=1.0):
    """PIL image or path -> float tensor (1, H, W), dark text on light, in [-1, 1]."""
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = crop_to_ink(img.convert("L"))
    w = min(MAX_W, max(8, round(img.width * H / img.height * stretch)))
    a = np.asarray(img.resize((w, H), Image.BILINEAR), dtype=np.float32) / 255.0
    if np.median(a) < 0.5:   # light text on dark background: flip polarity
        a = 1.0 - a
    return torch.from_numpy(a * 2 - 1)[None]


def crop_to_ink(img):
    """Trim blank margins (Fidel lines are full page width with lots of white space).
    Percentiles of ink positions ignore specks and thin page-edge lines."""
    g = np.asarray(img)
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ink.mean() > 0.5:
        ink = 1 - ink
    ys, xs = np.nonzero(ink)
    if len(xs) < 20:
        return img
    y0, y1 = np.percentile(ys, [0.2, 99.8]).astype(int)
    x0, x1 = np.percentile(xs, [0.05, 99.95]).astype(int)
    pad = max(2, (y1 - y0) // 8)
    return img.crop((max(0, x0 - 3 * pad), max(0, y0 - pad), min(g.shape[1], x1 + 3 * pad + 1), min(g.shape[0], y1 + pad + 1)))


class Charset:
    def __init__(self, chars):
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}   # 0 is the CTC blank

    def encode(self, text):
        return [self.index[c] for c in text if c in self.index]

    def decode(self, ids):
        """Greedy CTC: collapse repeats, drop blanks."""
        out, prev = [], 0
        for i in ids:
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)


def block(cin, cout, pool):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)] + (
        [nn.MaxPool2d(pool)] if pool else [])


class CRNN(nn.Module):
    def __init__(self, n_chars):
        super().__init__()
        self.cnn = nn.Sequential(                       # H 48 -> 1, W -> W/4
            *block(1, 64, 2), *block(64, 128, 2),
            *block(128, 256, None), *block(256, 256, (2, 1)),
            *block(256, 512, None), *block(512, 512, (2, 1)),
            nn.Conv2d(512, 512, (3, 1), bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.2))
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(512, n_chars + 1)

    def forward(self, x):                               # x: (B, 1, H, W)
        f = self.cnn(x).squeeze(2).transpose(1, 2)      # (B, W/4, 512)
        return self.fc(self.rnn(f)[0])                  # (B, W/4, classes)


def levenshtein(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


class Reader:
    """Loads a trained checkpoint and reads line images."""

    def __init__(self, ckpt, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt, map_location=self.device)
        self.charset = Charset(state["chars"])
        self.model = CRNN(len(state["chars"])).to(self.device).eval()
        self.model.load_state_dict(state["model"])

    @torch.inference_mode()
    def __call__(self, lines):
        return [self.charset.decode(self.model(load_line(l)[None].to(self.device))[0].argmax(-1).tolist())
                for l in lines]
