# Works on any Docker host, a phone with Termux+proot, or a small VPS.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    WORKDIR=/data

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /data

# The bot polls Telegram, so no ports or public URL are needed.
# Some free hosts want an open port; mab.bot starts a tiny health server when $PORT is set.
CMD ["python", "-m", "mab.bot"]
