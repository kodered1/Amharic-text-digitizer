"""Local web page and JSON API for pictures of Amharic text.

    python app.py            # then open http://127.0.0.1:7860

Page: Translate tab (picture -> Amharic + English, filed in runs/docs.json) and
Search tab (TF-IDF search over the filed pictures).
API, same JSON as the earlier Flask digitizer:
    GET  /health
    POST /api/process-ocr   {"docId", "docName", "imageUrl"} -> {..., "ocrText", "termFrequencies"}
    POST /api/search        {"query", "stored_documents": [...]} -> {"results": [...]}
"""
from amtrans import RUNS   # first: sets HF_HOME to D: before huggingface_hub (via gradio) reads it

import hashlib
import tempfile
import threading
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from amtrans import search
from amtrans.pipeline import Pipeline

pipe = Pipeline(RUNS / "ocr_best.pt")
store = search.DocStore(RUNS / "docs.json")
gpu = threading.Lock()   # one picture at a time: the CRNN and NLLB share a 4 GB GPU


def load(path):
    """Image file -> upright PIL image, with the file closed again (Windows temp cleanup)."""
    try:
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im)
            img.load()
            return img
    except UnidentifiedImageError as error:
        raise ValueError(f"Could not load image: {Path(path).name}") from error


def translate(path):
    """Translate tab: also files the OCR text in the store, keyed by the picture's content."""
    if not path:
        return "", ""
    with gpu:
        amharic, english = pipe(load(path))
    if amharic.strip():
        store.add({"docId": hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12], "docName": Path(path).name,
                   "ocrText": amharic, "termFrequencies": search.term_frequencies(amharic)})
    return amharic, english


def find(query):
    """Search tab: rows of (document, score, start of its text)."""
    return [[r["docName"], r["similarity"], r["content"][:200]] for r in search.rank(query, store.docs)]


def ocr_url(url):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "image"
        search.download_image(url, path)
        img = load(path)
    with gpu:
        return "\n".join(pipe.ocr(img))


with gr.Blocks(title="Amharic picture translator") as demo:
    gr.Markdown("# Amharic picture translator")
    with gr.Tab("Translate"):
        image = gr.Image(type="filepath", label="Picture of Amharic text")
        submit = gr.Button("Submit", variant="primary")
        with gr.Row():
            amharic = gr.Textbox(label="Amharic (OCR)")
            english = gr.Textbox(label="English")
        submit.click(translate, image, [amharic, english])
    with gr.Tab("Search"):
        gr.Markdown("Searches every picture translated on the Translate tab.")
        query = gr.Textbox(label="Search Amharic text", submit_btn=True)
        results = gr.Dataframe(headers=["Document", "Score", "Text"], interactive=False, wrap=True)
        query.submit(find, query, results)


api = FastAPI()
# open CORS as in the Flask version, so an existing browser client on another origin keeps working
api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


async def json_body(request):
    try:
        return await request.json()
    except ValueError:
        return None


@api.get("/health")
def health():
    return {"status": "ok"}


@api.post("/api/process-ocr")
async def process_ocr(request: Request):
    data = await json_body(request)
    if not isinstance(data, dict) or not data.get("imageUrl"):
        return JSONResponse({"error": "Missing 'imageUrl' in request body"}, 400)
    image_url = str(data["imageUrl"]).strip()
    try:
        text = await run_in_threadpool(ocr_url, image_url)
    except (ValueError, FileNotFoundError) as error:
        return JSONResponse({"error": str(error)}, 400)
    except Exception as error:
        return JSONResponse({"error": f"OCR failed: {error}"}, 500)
    return {"docId": data.get("docId"), "docName": data.get("docName", "Untitled Document"),
            "imageUrl": image_url, "ocrText": text, "termFrequencies": search.term_frequencies(text)}


@api.post("/api/search")
async def search_documents(request: Request):
    data = await json_body(request)
    if not isinstance(data, dict) or not data:
        return JSONResponse({"error": "Invalid JSON body"}, 400)
    return {"results": search.rank(data.get("query", ""), data.get("stored_documents", []))}


app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
