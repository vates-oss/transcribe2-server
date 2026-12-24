"""OpenAI-compatible transcription server for Cohere Transcribe 2.0 models.

Exposes POST /v1/audio/transcriptions (multipart: file, model, language,
response_format) and GET /v1/models, as expected by OpenWebUI and OpenAI
clients. response_format is json, text, or verbose_json for segments with
timestamps, split on silences. All models are loaded at startup; the request's "model" field picks
one.

Every model is loaded on every GPU the container sees, and one batch runs on a GPU at a time.
Short requests (live captions, dictation) go first: a long request takes a GPU one batch at a
time, its batches spread over the free GPUs, and short ones waiting run between its batches.

Environment variables:
  MODELS             comma-separated Hugging Face repos (default
                     CohereLabs/cohere-transcribe-2.0,CohereLabs/cohere-transcribe-2.0-nano).
                     Each is served under the repo name without its owner
                     (e.g. cohere-transcribe-2.0-nano). The first one is used
                     when a request has no "model" field.
  DTYPE              float16 (default, the P100 has no bfloat16) or float32
  CHUNK_BATCH_SIZE   chunks of 35 s transcribed at once (default 4, about
                     2 minutes of audio, about 3 s on the P100 with the 2B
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
  CUDA_VISIBLE_DEVICES  the GPUs to use (set from GPUS in .env by compose.yml);
                     with CUDA_DEVICE_ORDER=PCI_BUS_ID, its ids are those of nvidia-smi
"""
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager

import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from gpu_pool import GpuPool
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

NUM_GPUS = torch.cuda.device_count()
if NUM_GPUS == 0:
    raise SystemExit("No GPU visible: check GPUS in .env and the GPU reservation in compose.yml")
# nvidia-smi ids of cuda:0..n-1 for the logs, when CUDA_VISIBLE_DEVICES lists them.
_visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
GPU_NAMES = _visible if len(_visible) == NUM_GPUS else [str(i) for i in range(NUM_GPUS)]

# Served name -> (processor, [model on cuda:0, model on cuda:1...])
models: dict[str, tuple] = {}
for model_id in MODEL_IDS:
    log.info("Loading %s as %s on GPU %s", model_id, DTYPE, ", ".join(GPU_NAMES))
    replicas = []
    for index in range(NUM_GPUS):
        processor, model = load_model(model_id, DTYPE, f"cuda:{index}")
        replicas.append(model)
    models[model_id.split("/")[-1]] = (processor, replicas)
DEFAULT_MODEL = MODEL_IDS[0].split("/")[-1]
log.info(
    "Model loaded: %s; allocated per GPU: %s; %d chunks per batch, priority up to %g s of audio",
    ", ".join(models),
    ", ".join(f"{name} {torch.cuda.memory_allocated(i) / 2**30:.2f} GiB" for i, name in enumerate(GPU_NAMES)),
    CHUNK_BATCH_SIZE,
    PRIORITY_SECONDS,
)
if FORCE_LANGUAGE:
    log.info("Language forced to %s for every request", FORCE_LANGUAGE)

gpu_pool = GpuPool(NUM_GPUS)
app = FastAPI(title="Cohere Transcribe 2.0")


class GpuTurns:
    """Takes a GPU from the pool around each batch of one request, and notes the wait and the GPUs used.

    Batches of one request may run in parallel threads, so `waited` adds up the waits of all of them.
    """

    def __init__(self, priority: int) -> None:
        self.priority = priority
        self.waited = 0.0
        self.used: set[int] = set()
        self._lock = threading.Lock()

    @contextmanager
    def __call__(self):
        asked = time.monotonic()
        with gpu_pool.hold(self.priority) as index:
            with self._lock:
                self.waited += time.monotonic() - asked
                self.used.add(index)
            yield index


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
    processor, replicas = models[model_name]
    long_request = duration > PRIORITY_SECONDS
    gpu = GpuTurns(1 if long_request else 0)  # 0 goes first
    t0 = time.monotonic()
    try:
        if response_format == "verbose_json":
            segments = transcribe_segments(processor, replicas, audio, lang, CHUNK_BATCH_SIZE, gpu)
        else:
            text = transcribe(processor, replicas, audio, lang, CHUNK_BATCH_SIZE, gpu)
    except torch.cuda.OutOfMemoryError:
        for index in gpu.used:
            with torch.cuda.device(index):
                torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="Not enough GPU memory for this audio")
    elapsed = time.monotonic() - t0

    log.info(
        "Transcribed %.1f s of audio with %s (language %s%s%s) in %.1f s on GPU %s, %.1f s waiting for a GPU%s",
        duration,
        model_name,
        lang or "auto",
        f", requested {language or 'none'}" if FORCE_LANGUAGE else "",
        f", {len(segments)} segments" if response_format == "verbose_json" else "",
        elapsed,
        ", ".join(GPU_NAMES[i] for i in sorted(gpu.used)) or "none",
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
