# transcribe2: OpenAI-compatible server for Cohere Transcribe 2.0

OpenAI-compatible HTTP server (`/v1/audio/transcriptions`) for Cohere
Transcribe 2.0 speech recognition models (14 languages including French,
Apache 2.0). It serves OpenWebUI dictation, live BigBlueButton captions
through [bbb-livekit-stt](https://github.com/bigbluebutton/bbb-livekit-stt),
and transcription of whole recordings, on one or several GPUs.

Both models are loaded at startup; the request's `model` field picks one:

| Served name | Hugging Face repo | Parameters | Weights | French FLEURS WER* |
|---|---|---|---|---|
| `cohere-transcribe-2.0` (default) | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B | ~4.3 GB | 2.73 |
| `cohere-transcribe-2.0-nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M | ~0.9 GB | 4.31 |

\* Figures reported by Cohere on the model cards. Nano is less accurate,
especially when speakers switch languages, and about 3 times faster on the
P100 (see Performance on the P100).

Developed and tested on Tesla P100 16 GiB GPUs, which shape several choices
below. Listens on port 8010, on the GPUs listed in `GPUS` (GPU 0 by default,
see Several GPUs). Validated in float16: 2B in French, in English and with
automatic language detection; nano in French.

## Tesla P100 constraints (sm_60)

- **No vLLM**: Cohere's vLLM image (OpenAI-compatible API) requires sm_70 or
  newer. Hence this custom server based on `transformers`.
- **`transformers` 5.27.0 or newer**: first release with `cohere_asr_v2`.
- **No native bfloat16**: the models are loaded as float16 (~4.3 GiB for
  2B, ~0.9 GiB for nano). If the output is empty or garbled, switch to
  float32 (twice the memory).
- **PyTorch cu126 build**: cu128+ builds no longer include sm_60. torch
  2.14.1 is the last release with a cu126 build.

## Files

- `server.py`: the server (FastAPI). Its environment variables (`MODELS`,
  `DTYPE`, `CHUNK_BATCH_SIZE`, `API_KEY`, `DEFAULT_LANGUAGE`...) are
  described at the top of the file.
- `transcription.py`: model loading, audio decoding and batched
  transcription, shared by the server and the test script.
- `gpu_pool.py`: the pool of GPUs, which serves short requests first (see
  Sharing the GPUs).
- `compose.yml`: deployment on the GPUs of `GPUS` (default 0), port 8010.
- `Dockerfile`: Python 3.11, ffmpeg and the pinned Python packages. Runs the
  server by default.
- `requirements.in`: direct Python dependencies, pinned.
- `requirements.txt`: every Python package with its exact version and hashes,
  generated from `requirements.in` (see Dependencies).
- `test_transcribe.py`: tests a model alone on an audio file.
- `.github/workflows/docker-image.yml`: publishes the Docker image on version
  tags (see Releases).

## Installation

Clone this repository on the GPU server, then, from its folder:

### 1. Check the GPUs

```bash
nvidia-smi
```

Pick GPUs with about 7 GiB free each: both models in float16 (5.2 GiB) and
one batch (about 1 GiB with 4 chunks).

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

Arguments: `<audio> [float16|float32] [language|auto] [full|nano|<repo>] [chunk_batch_size]`.

- Model: `full` (2B, default), `nano`, or any Hugging Face repo id. Add
  `nano` after the language to test the nano model, e.g.
  `/audio/test.wav float16 fr nano`.
- Language: one of `ar de el en es fr it ja ko nl pl pt vi zh`.
- `auto`: automatic detection. The model does not return the detected
  language, only the text.
- `chunk_batch_size`: number of 35 s chunks transcribed at once (default 16),
  see Long audio.

To get test audio:

- Record yourself:
  `arecord -f S16_LE -r 16000 -c 1 -d 30 test.wav`
- Extract the audio of a BigBlueButton recording, on the BBB server:
  `ffmpeg -i /var/bigbluebutton/published/presentation/<id>/video/webcams.webm -ac 1 -ar 16000 -t 120 test.wav`

### 3. Start the server

```bash
docker volume create hf-cache   # already done if step 2 ran
echo "API_KEY=$(openssl rand -hex 24)" > .env
echo "GPUS=0" >> .env   # nvidia-smi ids, comma-separated (see Several GPUs)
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

This setting applies to all OpenWebUI users. To go through LiteLLM instead
(see Behind LiteLLM), use the gateway's URL and a LiteLLM key allowed to use
the model, preferably a key dedicated to dictation rather than the one
OpenWebUI uses for chat models.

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
  can read), `model`, `language` (optional), `response_format` (`json`,
  `text` or `verbose_json`). Returns `{"text": "..."}`, or segments with
  timestamps for `verbose_json` (see below).
- `GET /v1/models`: lists the loaded models.
- `GET /health`: no authentication.

Without `model`, the first model of `MODELS` is used (2B by default). An
unknown model name returns a 404 listing the available ones.

One batch runs on each GPU at a time, whatever the model, and short requests
go first (see Sharing the GPUs). If the
request has no language, or an unsupported one, the model detects it
(`DEFAULT_LANGUAGE=auto`). `fr-FR` is accepted as `fr`.

`FORCE_LANGUAGE` (unset by default) overrides the language of every request,
for every client including OpenWebUI. Set it in `.env`, then run
`docker compose up -d`:

- `FORCE_LANGUAGE=auto`: the model always detects the language, even when
  the client asks for one. The log then shows both, e.g.
  `(language auto, requested fr)`.
- `FORCE_LANGUAGE=fr`: always French.

### Timestamps (`verbose_json`)

With `response_format=verbose_json`, the audio is split on silences into
segments of at most 30 s, which are transcribed in batches:

```json
{
  "task": "transcribe",
  "language": "fr",
  "duration": 30.0,
  "text": "...",
  "segments": [
    {"id": 0, "start": 0.0, "end": 5.25, "text": "..."},
    {"id": 1, "start": 14.85, "end": 29.94, "text": "..."}
  ]
}
```

- `start` and `end` are in seconds from the beginning of the file. Gaps in
  the file's timestamps, as in BBB's per-microphone WebRTC recordings while a
  microphone sends nothing, count as silence, so times match the recording.
- `language` is the code used, or `null` when the model detected it: the
  model does not report the language it found.
- Only `id`, `start`, `end` and `text` of OpenAI's segment fields are filled.
- Splitting is energy-based: a frame of 30 ms is speech when it is 15 dB above
  the noise floor and above -45 dBFS. Pauses of 0.6 s or more end a segment.
  It suits microphone tracks, which browsers' noise suppression keeps quiet
  between words, better than noisy mixed recordings.
- Segments are transcribed without the context of their neighbours, so the
  joined text can differ slightly from `json` (punctuation at segment
  boundaries).

## Performance on the P100

Measured with `test_transcribe.py` in float16, on a French meeting
(torch 2.14.1+cu126). "One pass" runs were made before batching (see Long
audio), with all chunks on the GPU at once. The longest file is the whole
meeting, 46 min (2752 s).

| Model | Audio | Batching | Time | RTFx | Peak memory |
|---|---|---|---|---|---|
| 2B | 10 min | one pass | 8.1 s | 73.8 | 6.08 GiB |
| 2B | 30 min | one pass | 20.2 s | 88.9 | 10.08 GiB |
| 2B | 46 min | one pass | out of memory | | |
| 2B | 46 min | 16 chunks | 40.8 s | 67.5 | 5.78 GiB |
| 2B | 46 min | 4 chunks | 60.5 s | 45.5 | 4.48 GiB |
| 2B | 46 min | 1 chunk | 93.5 s | 29.4 | 4.16 GiB |
| nano | 10 min | one pass | 3.0 s | 202.2 | 2.95 GiB |
| nano | 30 min | one pass | 5.9 s | 307.0 | 6.95 GiB |
| nano | 46 min | one pass | out of memory | | |

- **Speed**: nano is about 3 times faster than 2B on the P100. Batching
  costs a little speed (RTFx 67.5 against 74 to 89 in one pass).
- **Accuracy**: nano transcripts are less accurate than 2B ones, but mostly
  correct.
- **Memory**: in one pass, both models needed about 0.2 GiB per minute of
  audio on top of their weights (4.04 GiB for 2B, 0.90 GiB for nano), so
  long files ran out of memory, nano included. With batches of 16 chunks,
  memory no longer depends on the audio length: 1.74 GiB on top of the
  weights for 2B.

### Choosing a model

- **Live transcription from BBB**: both models fit, since bbb-livekit-stt
  sends segments of 12 s at most. 2B is more accurate and the default.
  Nano is worth it if many participants speak at the same time: the server
  runs one batch at a time, and bbb-livekit-stt drops a request after 30 s.
- **OpenWebUI dictation**: short clips, either model works; 2B is more
  accurate.
- **Full recordings**: with batching, any length fits (46 min measured,
  see Long audio); nano is about 3 times faster.

## Behind LiteLLM

A [LiteLLM](https://docs.litellm.ai/) gateway in front of the server gives
clients one URL, one virtual key each, and usage tracking. Declare both
models in its configuration, with this server's `API_KEY` in its
environment, for example:

```yaml
model_list:
  - model_name: cohere-transcribe-2.0
    litellm_params:
      model: openai/cohere-transcribe-2.0
      api_base: http://<server IP>:8010/v1
      api_key: os.environ/TRANSCRIBE2_API_KEY
      timeout: 600
    model_info:
      mode: audio_transcription
  # Same for cohere-transcribe-2.0-nano
```

- Tested: `response_format=verbose_json` goes through LiteLLM unchanged
  (segments with `start` and `end`), and so do `language` and BBB's `.webm`
  tracks.
- Access is granted in LiteLLM's admin UI (`/ui`, admin role needed): add the
  models to the team, then to the virtual keys with a restricted model list.
  The auth cache can keep the old lists for 5 minutes.
- Clients then use the gateway's URL with their LiteLLM key instead of
  `API_KEY`.
- Short requests, such as live BBB captions, go first and wait at most one
  batch behind a long file (see Sharing the GPUs). Many short requests at once
  still queue: rate limits on the LiteLLM teams keep that in check.

## Use from bbb-livekit-stt

Tested on BBB 3.0.43 with bbb-livekit-stt v0.6.0. In the `.env` of
[bbb-livekit-stt](https://github.com/bigbluebutton/bbb-livekit-stt):

```
STT_PROVIDER=openai
OPENAI_BASE_URL=https://<LiteLLM gateway>   # or http://<server IP>:8010
OPENAI_API_KEY=<LiteLLM key of this BBB>       # or API_KEY from .env
OPENAI_STT_MODEL=cohere-transcribe-2.0
```

- No `/v1` at the end of `OPENAI_BASE_URL`: bbb-livekit-stt appends
  `/v1/audio/transcriptions` itself, unlike OpenWebUI.
- Use `cohere-transcribe-2.0-nano` as `OPENAI_STT_MODEL` for nano.
- Each participant's microphone is transcribed separately, so transcripts
  are attributed to users without diarization. Several people on one
  microphone end up attributed to one user.
- bbb-livekit-stt discards transcripts when the participant's language is
  `auto`: its OpenAI provider reads only the text of the response, and the
  model does not report the language it detects anyway. To keep automatic
  detection, force the BBB locale and let this server ignore it, in
  `/etc/bigbluebutton/bbb-html5.yml`:

  ```yaml
  public:
    app:
      audioCaptions:
        enabled: true
        provider: gladia   # server-side transcription, done by bbb-livekit-stt
        language:
          forceLocale: true
          locale: fr-FR
  ```

  and `FORCE_LANGUAGE=auto` in this server's `.env`. Transcripts are then in
  the language spoken, but all labelled `fr-FR` in BBB. Detection is less
  reliable on very short utterances: for meetings in French only, leave
  `FORCE_LANGUAGE` unset so that `fr` is used.
- The BBB VM must be able to reach LiteLLM, or port 8010 of the GPU server
  for direct access.

## Long audio

The processor splits audio longer than 35 s into chunks of at most 35 s,
each cut at the quietest 100 ms of its last 5 s, so words are not cut in
the middle. By default `generate` would run on all chunks at once, which is
why memory grew with the audio length in the measurements above.

`transcription.py` runs the chunks in batches of `CHUNK_BATCH_SIZE` (default
4, about 2 minutes of audio), then decodes all of them together, so the text
is the same as in one pass. Memory then depends on the batch size, not on the
audio length: about 0.2 GiB per minute of a batch, so about 2 GiB on top of
the weights with 16 chunks. A smaller batch uses less memory and can be a bit
slower. The default was 16 until short requests were given priority: smaller
batches let them through sooner (see Sharing the GPUs).

Checked on CPU with nano, torch 2.14.1 and transformers 5.27.0: same text
with batches of 1, 2 and all of the 7 chunks of a 203 s file. On the P100
with 2B, the 46 min meeting that ran out of memory in one pass is
transcribed in batches of 16 chunks with a peak of 5.78 GiB (see Performance
on the P100), and its first 10 minutes match the one-pass transcript.

## Sharing the GPUs

Live captions (bbb-livekit-stt gives up after 30 s), OpenWebUI dictation and
long files (recordings, uploads) share the GPUs. One batch runs on a GPU at a
time, and a GPU is taken from the pool (`gpu_pool.py`) per batch, not per
request:

- A request with at most `PRIORITY_SECONDS` of audio (default 30) is short.
  Short requests go before long ones, in order of arrival.
- A long request takes a GPU again for each batch of `CHUNK_BATCH_SIZE`
  chunks, behind the requests already waiting. When every GPU is busy, a
  short request therefore waits at most one batch: about 3 s with 4 chunks
  on the P100 with 2B, instead of the whole file (1 min for the 46 min
  meeting). Long requests take turns batch by batch.
- Decoding the audio and preparing the features run outside the pool, and a
  waiting request holds no GPU memory.
- The log line of each request gives the GPUs its batches ran on, the time
  they spent waiting for a GPU (added up over its batches), and marks long
  requests.

### Several GPUs

`GPUS` in `.env` lists the GPUs to use, as `nvidia-smi` numbers them
(`GPUS=4,5,6,7`; default 0). `compose.yml` reserves all GPUs for the
container and passes `GPUS` as `CUDA_VISIBLE_DEVICES`, with
`CUDA_DEVICE_ORDER=PCI_BUS_ID` so that the numbers match `nvidia-smi`. To
change them, edit `.env` and run `docker compose up -d`.

- Every model is loaded on every listed GPU (check each has about 7 GiB
  free, see Check the GPUs). The startup log gives the memory used on each.
- A batch runs on whichever GPU is free. The batches of one long request run
  in parallel, one per GPU, so a recording is transcribed up to n times
  faster with n GPUs, and a short request gets a GPU at once unless they are
  all busy.
- No GPU is set aside for live captions: a GPU kept for them would sit idle
  most of the time, while recordings could use it.

Checked on CPU with nano: an 8 s request sent while a 203 s `verbose_json`
request was running waited 1.1 s (one batch) and answered in 2.0 s, instead
of waiting for the whole long request (16 s).

Batch size on the P100 with 2B, on the 46 min meeting (79 chunks, see
Performance on the P100): smaller batches make long files slower, but cut
the wait of short requests.

| Chunks per batch | Whole file | One batch (short requests wait at most) |
|---|---|---|
| 16 | 40.8 s | about 8 s |
| 4 (default) | 60.5 s | about 3 s |
| 1 | 93.5 s | about 1.2 s |

Long files run in the background (recordings, uploads), so 4 keeps live
captions close to real time for about 50 % more time on long files.

## Dependencies

Every version is pinned so that a rebuild gives the same image: the
`python:3.11.18-slim-trixie` base image, and all Python packages with their
hashes in `requirements.txt`. torch comes from the PyTorch cu126 index, the
rest from PyPI.

To upgrade, edit the versions in `requirements.in`, then regenerate
`requirements.txt` with [uv](https://docs.astral.sh/uv/) and rebuild:

```bash
uv pip compile requirements.in -o requirements.txt \
  --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
  --index https://download.pytorch.org/whl/cu126 \
  --generate-hashes --emit-index-url --no-header
```

torch must stay on a release with a cu126 build: newer CUDA builds no longer
support the P100.

## Releases

Pushing a version tag to GitHub builds the image and publishes it on
`ghcr.io`, under the name of the GitHub repository:

```bash
git tag v1.0.0
git push <GitHub remote> v1.0.0
```

`v1.0.0` gives the image tags `1.0.0`, `1.0` and `latest`. A pre-release such
as `v1.1.0-rc.1` only gives `1.1.0-rc.1`. The model weights are not in the
image: they are downloaded at the first start.

To run a published image instead of building it, from this folder:

```bash
docker pull ghcr.io/<owner>/<repository>:1.0.0
docker tag ghcr.io/<owner>/<repository>:1.0.0 transcribe2
docker compose up -d --no-build
```

## Limitations

- No diarization: `verbose_json` timestamps segments, not speakers. In BBB,
  transcribe each participant's microphone track separately instead.
- Timestamps are per segment, not per word.

## License

MIT, see `LICENSE`. The Cohere Transcribe 2.0 models are under Apache 2.0.
