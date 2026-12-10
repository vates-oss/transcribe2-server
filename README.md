# Transcribe2: transcription server for OpenWebUI

OpenAI-compatible HTTP server (`/v1/audio/transcriptions`) for Cohere
Transcribe 2.0 speech recognition models (14 languages including French,
Apache 2.0). It is the speech-to-text engine of OpenWebUI, used to dictate
messages to LLMs.

Both models are loaded at startup; the request's `model` field picks one:

| Served name | Hugging Face repo | Parameters | Weights | French FLEURS WER* |
|---|---|---|---|---|
| `cohere-transcribe-2.0` (default) | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B | ~4.3 GB | 2.73 |
| `cohere-transcribe-2.0-nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M | ~0.9 GB | 4.31 |

\* Figures reported by Cohere on the model cards. Nano is about twice as fast
but less accurate, especially when speakers switch languages.

Developed and tested on a Tesla P100 16 GiB GPU, port 8010. Validated in French, in English and with
automatic language detection (float16, 2B model).

## Tesla P100 constraints (sm_60)

- **No vLLM**: Cohere's vLLM image (OpenAI-compatible API) requires sm_70 or
  newer. Hence this custom server based on `transformers`.
- **`transformers` from the `main` branch**: `cohere_asr_v2` is not in a
  release yet.
- **No native bfloat16**: the models are loaded as float16 (~4.3 GiB for
  2B, ~0.9 GiB for nano). If the output is empty or garbled, switch to
  float32 (twice the memory).
- **PyTorch cu126 build**: cu128+ builds no longer include sm_60.

## Files

- `server.py`: the server (FastAPI). Its environment variables (`MODELS`,
  `DTYPE`, `API_KEY`, `DEFAULT_LANGUAGE`...) are described at the top of the
  file.
- `compose.yml`: deployment on GPU 0, port 8010.
- `Dockerfile`: Python 3.11, PyTorch cu126, `transformers` main. Runs the
  server by default.
- `test_transcribe.py`: tests a model alone on an audio file.

## Installation

Clone this repository on the GPU server, then, from its folder:

### 1. Check the GPU

```bash
nvidia-smi -i 0
```

### 2. Validate the model on the GPU

Before starting the server, `test_transcribe.py` checks that the model works
on the card. It prints the architectures PyTorch was compiled for (`sm_60`
must be listed), the transcription time, the RTFx and the peak GPU memory.

```bash
docker build -t transcribe2 .
mkdir -p audio   # put a test .wav file here
docker run --rm --gpus '"device=0"' \
  -v hf-cache:/root/.cache/huggingface -v "$PWD/audio:/audio" \
  transcribe2 python test_transcribe.py /audio/test.wav float16 fr
```

Arguments: `<audio> [float16|float32] [language|auto] [full|nano|<repo>]`.

- Model: `full` (2B, default), `nano`, or any Hugging Face repo id. Add
  `nano` after the language to test the nano model, e.g.
  `/audio/test.wav float16 fr nano`.
- Language: one of `ar de el en es fr it ja ko nl pl pt vi zh`.
- `auto`: automatic detection. The model does not return the detected
  language, only the text.

To get test audio:

- Record yourself:
  `arecord -f S16_LE -r 16000 -c 1 -d 30 test.wav`
- Extract the audio of a BBB recording, on the BBB server:
  `ffmpeg -i /var/bigbluebutton/published/presentation/<id>/video/webcams.webm -ac 1 -ar 16000 -t 120 test.wav`

### 3. Start the server

```bash
docker volume create hf-cache   # already done if step 2 ran
echo "API_KEY=$(openssl rand -hex 24)" > .env
docker compose up -d --build
docker compose logs -f   # wait for "Model loaded"
```

### 4. Test the server

```bash
source .env
curl -sS -w '\nHTTP %{http_code}\n' http://localhost:8010/health
curl -sS http://localhost:8010/v1/audio/transcriptions \
  -H "Authorization: Bearer $API_KEY" \
  -F file=@audio/test.wav -F model=cohere-transcribe-2.0
```

### 5. Connect it to OpenWebUI

*Admin Panel → Settings → Audio → Speech-to-Text*:

- Engine: `OpenAI`
- API Base URL: `http://<server IP>:8010/v1`. Not `localhost`: inside the
  OpenWebUI container, `localhost` is the container itself.
- API Key: the value of `API_KEY` in `.env`
- STT Model: `cohere-transcribe-2.0`, or `cohere-transcribe-2.0-nano`

This setting applies to all OpenWebUI users and replaces the previous STT
engine.

## Updating

```bash
git pull
docker compose up -d --build
```

Dictation in OpenWebUI is unavailable during the restart, until the
"Model loaded" message.

The downloaded weights (~5.2 GB for both models) live in the `hf-cache` Docker volume, not in
the folder: they stay in place if the folder is moved or deleted.
`compose.yml` declares the volume `external`, so `docker compose down -v`
does not delete it either. The `.env` file is not tracked by Git: keep it,
it holds the key configured in OpenWebUI.

## API

- `POST /v1/audio/transcriptions`: multipart with `file` (any format ffmpeg
  can read), `model`, `language` (optional), `response_format` (`json` or
  `text`). Returns `{"text": "..."}`.
- `GET /v1/models`: lists the loaded models.
- `GET /health`: no authentication.

Without `model`, the first model of `MODELS` is used (2B by default). An
unknown model name returns a 404 listing the available ones.

Only one transcription runs on the GPU at a time, whatever the model; the
others wait. If the
request has no language, or an unsupported one, the model detects it
(`DEFAULT_LANGUAGE=auto`). `fr-FR` is accepted as `fr`.

## Limitations

- No timestamps or diarization in responses (`json` and `text` only).
- Long audio: the whole file is transcribed in one pass, and GPU memory
  grows with its length. Measured with `test_transcribe.py` in float16, on a
  French meeting, on the P100 (torch 2.14.1+cu126):

  | Model | Audio | Time | RTFx | Peak memory |
  |---|---|---|---|---|
  | 2B | 10 min | 8.1 s | 73.8 | 6.08 GiB |
  | 2B | 30 min | 20.2 s | 88.9 | 10.08 GiB |
  | 2B | 60 min | out of memory | | |
  | nano | 10 min | 3.0 s | 202.2 | 2.95 GiB |
  | nano | 30 min | 5.9 s | 307.0 | 6.95 GiB |
  | nano | 60 min | out of memory | | |

  Both models need about 0.2 GiB per minute of audio on top of their
  weights (4.04 GiB for 2B, 0.90 GiB for nano). 60 minutes would need about
  16 GiB with 2B and 13 GiB with nano, more than was free: these runs shared
  the GPU with the server, which holds its own copy of the models. Nano is
  about 3 times faster; its transcripts are less accurate but mostly
  correct. Live transcription from BBB (bbb-livekit-stt) sends segments of
  12 s at most, so it is not affected.
