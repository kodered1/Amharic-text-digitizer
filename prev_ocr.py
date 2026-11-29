import os
from pathlib import Path

import cv2
import pytesseract

# Windows installs keep the binary off PATH. Docker and Linux put it on PATH.
_tesseract_cmd = os.environ.get("TESSERACT_CMD")
if not _tesseract_cmd and os.name == "nt":
    _windows_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(_windows_default):
        _tesseract_cmd = _windows_default
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd

OCR_LANGUAGE = "amh"
OCR_CONFIG = "--oem 1 --psm 6"


def preprocess_image(image_path):
    """Prepare a document image for OCR and return a black-and-white array."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    enlarged = cv2.resize(
        gray,
        (width * 2, height * 2),
        interpolation=cv2.INTER_CUBIC,
    )

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(enlarged)
    denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
    processed = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return cv2.copyMakeBorder(
        processed,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=255,
    )


def extract_amharic_text(image_path):
    """Extract Amharic text from a local image path."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    processed_image = preprocess_image(path)
    extracted_text = pytesseract.image_to_string(
        processed_image,
        lang=OCR_LANGUAGE,
        config=OCR_CONFIG,
    )
    return extracted_text.replace("\x0c", "").strip()
