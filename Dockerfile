FROM python:3.12-slim-bookworm

# Tesseract plus the Amharic traineddata, so the image does not depend on
# a host install of amh.traineddata. OpenCV needs the shared libraries below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-amh \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ocr.py ./

# Default for local `docker run`. Render overrides PORT at runtime.
ENV PORT=5000
EXPOSE 5000

# Shell form so ${PORT} is expanded. exec lets Render stop gunicorn cleanly.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers ${WEB_CONCURRENCY:-2} --timeout 120 app:app"]
