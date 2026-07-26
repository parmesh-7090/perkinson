# syntax=docker/dockerfile:1.5

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/app/bin:${PATH}"

WORKDIR /opt/app

# Install build dependencies and FFmpeg
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        ffmpeg \
        git \
        libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Copy dependency manifests first for better build caching
COPY requirements.txt ./requirements.txt
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt

# Copy application code
COPY . .

# Create non-root user for runtime safety
RUN adduser --disabled-password --gecos "" voicepd && \
    chown -R voicepd:voicepd /opt/app
USER voicepd

# Gunicorn binds to port 8000 by default; expose for clarity
EXPOSE 8000

# Start the Flask app via Gunicorn
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:8000", "--log-level", "info"]

