"""OpenAI-compatible transcription server for Cohere Transcribe 2.0 models.

Exposes POST /v1/audio/transcriptions (multipart: file, model, language,
response_format) and GET /v1/models, as expected by OpenWebUI and OpenAI
clients. response_format is json, text, or verbose_json for segments with
timestamps, split on silences. All models are loaded at startup; the request's "model" field picks
one. Only one request runs on the GPU at a time.

Environment variables:
  MODELS             comma-separated Hugging Face repos (default
                     CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano).
                     Each is served under the repo name without its owner
                     (e.g. cohere-transcribe-2.0-nano). The first one is used
                     when a request has no "model" field.
  DTYPE              float16 (default, the P100 has no bfloat16) or float32
  CHUNK_BATCH_SIZE   chunks of 35 s transcribed at once (default 16, about
                     9 minutes of audio); caps GPU memory on long audio
  DEFAULT_LANGUAGE   language code, or "auto" (default), used when the request has none
  FORCE_LANGUAGE     if set, language code or "auto" used for every request,
                     whatever language it asks for (default unset). "auto"
                     lets the model detect the language even when a client,
                     such as bbb-livekit-stt with a forced BBB locale, always
                     sends one.
  API_KEY            if set, requires "Authorization: Bearer <API_KEY>"
"""
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time

import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from transcription import SAMPLING_RATE, SUPPORTED_LANGUAGES, load_audio, load_model, transcribe, transcribe_segments

MODEL_IDS = [
    m.strip()
    for m in os.environ.get(
        "MODELS", "CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano"
    ).split(",")
    if m.strip()
]
DTYPE = getattr(torch, os.environ.get("DTYPE", "float16"))
CHUNK_BATCH_SIZE = int(os.environ.get("CHUNK_BATCH_SIZE", "16"))
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "auto")
FORCE_LANGUAGE = os.environ.get("FORCE_LANGUAGE", "").strip().lower() or None
if FORCE_LANGUAGE and FORCE_LANGUAGE != "auto" and FORCE_LANGUAGE not in SUPPORTED_LANGUAGES:
    raise SystemExit(
        f"FORCE_LANGUAGE={FORCE_LANGUAGE!r} is not 'auto' or one of: {' '.join(sorted(SUPPORTED_LANGUAGES))}"
    )
API_KEY = os.environ.get("API_KEY") or None

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("transcribe2")

# Served name -> (processor, model)
models: dict[str, tuple] = {}
for model_id in MODEL_IDS:
    log.info("Loading %s as %s", model_id, DTYPE)
    models[model_id.split("/")[-1]] = load_model(model_id, DTYPE)
DEFAULT_MODEL = MODEL_IDS[0].split("/")[-1]
log.info(
    "Model loaded: %s, %.2f GiB allocated, %d chunks per batch",
    ", ".join(models),
    torch.cuda.memory_allocated() / 2**30,
    CHUNK_BATCH_SIZE,
)
if FORCE_LANGUAGE:
    log.info("Language forced to %s for every request", FORCE_LANGUAGE)

gpu_lock = threading.Lock()
app = FastAPI(title="Cohere Transcribe 2.0")


def check_auth(authorization: str | None = Header(default=None)) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def resolve_language(language: str | None) -> str | None:
    """'fr', 'fr-FR' or 'fr_FR' -> 'fr'; 'auto', empty or unsupported -> None (auto-detection)."""
    code = (language or DEFAULT_LANGUAGE).strip().lower().replace("_", "-").split("-")[0]
    return code if code in SUPPORTED_LANGUAGES else None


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
    if response_format not in ("json", "text", "verbose_json"):
        raise HTTPException(status_code=400, detail="Supported response_format values: json, text, verbose_json")
    model_name = model_name or DEFAULT_MODEL
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Unknown model {model_name!r}, available: {', '.join(models)}")

    lang = resolve_language(FORCE_LANGUAGE or language)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "input")
        with open(src, "wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            audio = load_audio(src)
        except subprocess.CalledProcessError as e:
            raise HTTPException(status_code=400, detail=f"Unreadable audio: {e.stderr.decode(errors='replace')[-500:]}")

    duration = len(audio) / SAMPLING_RATE
    processor, model = models[model_name]
    t0 = time.time()
    with gpu_lock:
        try:
            if response_format == "verbose_json":
                segments = transcribe_segments(processor, model, audio, lang, CHUNK_BATCH_SIZE)
            else:
                text = transcribe(processor, model, audio, lang, CHUNK_BATCH_SIZE)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise HTTPException(status_code=503, detail="Not enough GPU memory for this audio")
    elapsed = time.time() - t0

    log.info(
        "Transcribed %.1f s of audio with %s (language %s%s%s) in %.1f s",
        duration,
        model_name,
        lang or "auto",
        f", requested {language or 'none'}" if FORCE_LANGUAGE else "",
        f", {len(segments)} segments" if response_format == "verbose_json" else "",
        elapsed,
    )
    if response_format == "verbose_json":
        # The fields of OpenAI's verbose_json that this model can fill. "language" is the code
        # used, or null when the model detected it: it does not report which language it found.
        return {
            "task": "transcribe",
            "language": lang,
            "duration": round(duration, 2),
            "text": " ".join(segment["text"] for segment in segments),
            "segments": [{"id": index, **segment} for index, segment in enumerate(segments)],
        }
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}
