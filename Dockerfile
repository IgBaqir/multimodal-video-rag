# syntax=docker/dockerfile:1
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

# System dependencies required by OpenCV and Whisper (ffmpeg)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Prepare runtime directories
RUN mkdir -p processed_videos chroma_db temp /app/.cache/huggingface

# Persist processed outputs and vector DB across runs
VOLUME ["/app/processed_videos", "/app/chroma_db", "/app/.cache/huggingface"]

# Default command: processing pipeline (override to use Q&A)
CMD ["python", "process_video.py"]