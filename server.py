"""OpenAI-compatible transcription server for Cohere Transcribe 2.0 models.

Exposes POST /v1/audio/transcriptions (multipart: file, model, language,
response_format) and GET /v1/models, as expected by OpenWebUI and OpenAI
clients. All models are loaded at startup; the request's "model" field picks
one. Only one request runs on the GPU at a time.

Environment variables:
  MODELS             comma-separated Hugging Face repos (default
                     CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano).
                     Each is served under the repo name without its owner
                     (e.g. cohere-transcribe-2.0-nano). The first one is used
                     when a request has no "model" field.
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

MODEL_IDS = [
    m.strip()
    for m in os.environ.get(
        "MODELS", "CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano"
    ).split(",")
    if m.strip()
]
DTYPE = getattr(torch, os.environ.get("DTYPE", "float16"))
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "auto")
API_KEY = os.environ.get("API_KEY") or None

SUPPORTED_LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("transcribe2")

# Served name -> (processor, model)
models: dict[str, tuple] = {}
for model_id in MODEL_IDS:
    log.info("Loading %s as %s", model_id, DTYPE)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=DTYPE).to("cuda").eval()
    models[model_id.split("/")[-1]] = (processor, model)
DEFAULT_MODEL = MODEL_IDS[0].split("/")[-1]
log.info("Model loaded: %s, %.2f GiB allocated", ", ".join(models), torch.cuda.memory_allocated() / 2**30)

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


def transcribe_file(model_name: str, path: str, language: str | None) -> str:
    processor, model = models[model_name]
    inputs = processor.apply_transcription_request(path, language=language).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    return processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models", dependencies=[Depends(check_auth)])
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": name, "object": "model", "owned_by": "cohere"} for name in models],
    }


@app.post("/v1/audio/transcriptions", dependencies=[Depends(check_auth)])
def transcriptions(
    file: UploadFile = File(...),
    model_name: str | None = Form(None, alias="model"),
    language: str | None = Form(None),
    response_format: str = Form("json"),
):
    if response_format not in ("json", "text"):
        raise HTTPException(status_code=400, detail="Supported response_format values: json, text")
    model_name = model_name or DEFAULT_MODEL
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Unknown model {model_name!r}, available: {', '.join(models)}")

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
                text = transcribe_file(model_name, wav, lang)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise HTTPException(status_code=503, detail="Not enough GPU memory for this audio")
        elapsed = time.time() - t0

    log.info(
        "Transcribed %.1f s of audio with %s (language %s) in %.1f s", duration, model_name, lang or "auto", elapsed
    )
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}
