FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg git \
 && rm -rf /var/lib/apt/lists/*

# cu126 builds still include sm_60 (Pascal / P100), unlike cu128+ builds.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu126

# cohere_asr_v2 support is only on the transformers main branch for now.
RUN pip install --no-cache-dir \
    "transformers[audio] @ git+https://github.com/huggingface/transformers" \
    accelerate soundfile librosa \
    fastapi uvicorn python-multipart

WORKDIR /app
COPY test_transcribe.py server.py ./
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
