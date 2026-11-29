import os
os.environ["OCR_DEBUG_DIR"] = r"C:\ocr_debug"

from prev_ocr import extract_amharic_text as old
from ocr import extract_amharic_text as new
p = "test doc3.jpg"
open("old.txt", "w", encoding="utf-8").write(old(p))
open("new.txt", "w", encoding="utf-8").write(new(p))