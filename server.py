"""OpenAI-compatible transcription server for Cohere Transcribe 2.0 models.

Exposes POST /v1/audio/transcriptions (multipart: file, model, language,
response_format) and GET /v1/models, as expected by OpenWebUI and OpenAI
clients. response_format is json, text, or verbose_json for segments with
timestamps, split on silences. All models are loaded at startup; the request's "model" field picks
one.

One batch runs on the GPU at a time. Short requests (live captions, dictation) go first: a long
request takes the GPU one batch at a time, and short ones waiting run between its batches.

Environment variables:
  MODELS             comma-separated Hugging Face repos (default
                     CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano).
                     Each is served under the repo name without its owner
                     (e.g. cohere-transcribe-2.0-nano). The first one is used
                     when a request has no "model" field.
  DTYPE              float16 (default, the P100 has no bfloat16) or float32
  CHUNK_BATCH_SIZE   chunks of 35 s transcribed at once (default 4, about
                     2 minutes of audio, about 2 s on the P100 with the 2B
                     model); caps GPU memory on long audio, and how long a
                     short request can wait behind a long one
  PRIORITY_SECONDS   requests with at most this much audio go first
                     (default 30)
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
import time
from contextlib import contextmanager

import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from priority_lock import PriorityLock
from transcription import SAMPLING_RATE, SUPPORTED_LANGUAGES, load_audio, load_model, transcribe, transcribe_segments

MODEL_IDS = [
    m.strip()
    for m in os.environ.get(
        "MODELS", "CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano"
    ).split(",")
    if m.strip()
]
DTYPE = getattr(torch, os.environ.get("DTYPE", "float16"))
CHUNK_BATCH_SIZE = int(os.environ.get("CHUNK_BATCH_SIZE", "4"))
PRIORITY_SECONDS = float(os.environ.get("PRIORITY_SECONDS", "30"))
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
    "Model loaded: %s, %.2f GiB allocated, %d chunks per batch, priority up to %g s of audio",
    ", ".join(models),
    torch.cuda.memory_allocated() / 2**30,
    CHUNK_BATCH_SIZE,
    PRIORITY_SECONDS,
)
if FORCE_LANGUAGE:
    log.info("Language forced to %s for every request", FORCE_LANGUAGE)

gpu_lock = PriorityLock()
app = FastAPI(title="Cohere Transcribe 2.0")


class GpuTurns:
    """Takes the GPU lock around each batch of one request, and adds up the time spent waiting."""

    def __init__(self, priority: int) -> None:
        self.priority = priority
        self.waited = 0.0

    @contextmanager
    def __call__(self):
        asked = time.monotonic()
        with gpu_lock.hold(self.priority):
            self.waited += time.monotonic() - asked
            yield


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
    long_request = duration > PRIORITY_SECONDS
    gpu = GpuTurns(1 if long_request else 0)  # 0 goes first
    t0 = time.monotonic()
    try:
        if response_format == "verbose_json":
            segments = transcribe_segments(processor, model, audio, lang, CHUNK_BATCH_SIZE, gpu)
        else:
            text = transcribe(processor, model, audio, lang, CHUNK_BATCH_SIZE, gpu)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="Not enough GPU memory for this audio")
    elapsed = time.monotonic() - t0

    log.info(
        "Transcribed %.1f s of audio with %s (language %s%s%s) in %.1f s, %.1f s of it waiting for the GPU%s",
        duration,
        model_name,
        lang or "auto",
        f", requested {language or 'none'}" if FORCE_LANGUAGE else "",
        f", {len(segments)} segments" if response_format == "verbose_json" else "",
        elapsed,
        gpu.waited,
        " (long request)" if long_request else "",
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
