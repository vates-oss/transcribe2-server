# Every version is pinned so that a rebuild gives the same image: the base
# image tag, and all Python packages with their hashes in requirements.txt.
FROM python:3.11.18-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

COPY priority_lock.py transcription.py server.py test_transcribe.py ./
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
