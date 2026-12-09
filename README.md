# Transcribe2: transcription server for OpenWebUI

OpenAI-compatible HTTP server (`/v1/audio/transcriptions`) for the
[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
model (2B-parameter ASR, 14 languages including French, Apache 2.0). It is
the speech-to-text engine of OpenWebUI, used to dictate messages to LLMs.

Developed and tested on a Tesla P100 16 GiB GPU, port 8010. Validated in French, in English and with
automatic language detection (float16).

## Tesla P100 constraints (sm_60)

- **No vLLM**: Cohere's vLLM image (OpenAI-compatible API) requires sm_70 or
  newer. Hence this custom server based on `transformers`.
- **`transformers` from the `main` branch**: `cohere_asr_v2` is not in a
  release yet.
- **No native bfloat16**: the model is loaded as float16 (~4.3 GiB). If the
  output is empty or garbled, switch to float32 (~9 GiB).
- **PyTorch cu126 build**: cu128+ builds no longer include sm_60.

## Files

- `server.py`: the server (FastAPI). Its environment variables (`DTYPE`,
  `API_KEY`, `DEFAULT_LANGUAGE`...) are described at the top of the file.
- `compose.yml`: deployment on GPU 0, port 8010.
- `Dockerfile`: Python 3.11, PyTorch cu126, `transformers` main. Runs the
  server by default.
- `test_transcribe.py`: tests the model alone on an audio file.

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

Arguments: `<audio> [float16|float32] [language|auto]`.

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
- STT Model: `cohere-transcribe-2.0`

This setting applies to all OpenWebUI users and replaces the previous STT
engine.

## Updating

```bash
git pull
docker compose up -d --build
```

Dictation in OpenWebUI is unavailable during the restart, until the
"Model loaded" message.

The downloaded weights (~4.3 GB) live in the `hf-cache` Docker volume, not in
the folder: they stay in place if the folder is moved or deleted.
`compose.yml` declares the volume `external`, so `docker compose down -v`
does not delete it either. The `.env` file is not tracked by Git: keep it,
it holds the key configured in OpenWebUI.

## API

- `POST /v1/audio/transcriptions`: multipart with `file` (any format ffmpeg
  can read), `model`, `language` (optional), `response_format` (`json` or
  `text`). Returns `{"text": "..."}`.
- `GET /v1/models`: lists the `cohere-transcribe-2.0` model.
- `GET /health`: no authentication.

Only one transcription runs on the GPU at a time; the others wait. If the
request has no language, or an unsupported one, the model detects it
(`DEFAULT_LANGUAGE=auto`). `fr-FR` is accepted as `fr`.

## Limitations

- No timestamps or diarization in responses (`json` and `text` only).
- Long audio is untested. The model splits audio longer than 35 s, but the
  memory needed for a one-hour webinar has yet to be measured.
