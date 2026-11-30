"""Local web page: upload a picture of Amharic text, get the Amharic and English.

    python app.py            # then open http://127.0.0.1:7860
"""
from amtrans import RUNS   # first: sets HF_HOME to D: before huggingface_hub (via gradio) reads it
from amtrans.pipeline import Pipeline

import gradio as gr

pipe = Pipeline(RUNS / "ocr_best.pt")

gr.Interface(
    fn=pipe,
    inputs=gr.Image(type="pil", label="Picture of Amharic text"),
    outputs=[gr.Textbox(label="Amharic (OCR)"), gr.Textbox(label="English")],
    title="Amharic picture translator",
    flagging_mode="never",
).launch()
