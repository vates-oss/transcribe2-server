"""OpenAI-compatible transcription server for Cohere Transcribe 2.0.

Exposes POST /v1/audio/transcriptions (multipart: file, model, language,
response_format) and GET /v1/models, as expected by OpenWebUI and OpenAI
clients. Only one request runs on the GPU at a time.

Environment variables:
  MODEL_ID           Hugging Face repo (default CohereLabs/cohere-transcribe-2.0)
  SERVED_MODEL_NAME  name listed in /v1/models (default cohere-transcribe-2.0)
  DTYPE              float16 (default, the P100 has no bfloat16) or float32
  DEFAULT_LANGUAGE   language code, or "auto" (default), used when the request has none
  API_KEY            if set, requires "Authorization: Bearer <API_KEY>"
"""
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time

import librosa
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = os.environ.get("MODEL_ID", "CohereLabs/cohere-transcribe-2.0")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "cohere-transcribe-2.0")
DTYPE = getattr(torch, os.environ.get("DTYPE", "float16"))
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "auto")
API_KEY = os.environ.get("API_KEY") or None

SUPPORTED_LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("transcribe2")

log.info("Loading %s as %s", MODEL_ID, DTYPE)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, dtype=DTYPE).to("cuda").eval()
log.info("Model loaded, %.2f GiB allocated", torch.cuda.memory_allocated() / 2**30)

gpu_lock = threading.Lock()
app = FastAPI(title="Cohere Transcribe 2.0")


def check_auth(authorization: str | None = Header(default=None)) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def resolve_language(language: str | None) -> str | None:
    """'fr', 'fr-FR' or 'fr_FR' -> 'fr'; 'auto', empty or unsupported -> None (auto-detection)."""
    code = (language or DEFAULT_LANGUAGE).strip().lower().replace("_", "-").split("-")[0]
    return code if code in SUPPORTED_LANGUAGES else None


def to_wav(src: str, dst: str) -> None:
    """Convert any input format (webm, mp3, ogg...) to 16 kHz mono wav."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", dst],
        check=True,
        capture_output=True,
    )


def transcribe_file(path: str, language: str | None) -> str:
    inputs = processor.apply_transcription_request(path, language=language).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    return processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models", dependencies=[Depends(check_auth)])
def list_models() -> dict:
    return {"object": "list", "data": [{"id": SERVED_MODEL_NAME, "object": "model", "owned_by": "cohere"}]}


@app.post("/v1/audio/transcriptions", dependencies=[Depends(check_auth)])
def transcriptions(
    file: UploadFile = File(...),
    model_name: str = Form(SERVED_MODEL_NAME, alias="model"),
    language: str | None = Form(None),
    response_format: str = Form("json"),
):
    if response_format not in ("json", "text"):
        raise HTTPException(status_code=400, detail="Supported response_format values: json, text")

    lang = resolve_language(language)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "input")
        wav = os.path.join(tmp, "audio.wav")
        with open(src, "wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            to_wav(src, wav)
        except subprocess.CalledProcessError as e:
            raise HTTPException(status_code=400, detail=f"Unreadable audio: {e.stderr.decode(errors='replace')[-500:]}")

        duration = librosa.get_duration(path=wav)
        t0 = time.time()
        with gpu_lock:
            try:
                text = transcribe_file(wav, lang)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise HTTPException(status_code=503, detail="Not enough GPU memory for this audio")
        elapsed = time.time() - t0

    log.info("Transcribed %.1f s of audio (language %s) in %.1f s", duration, lang or "auto", elapsed)
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}
