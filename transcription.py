"""Transcription helpers shared by the server and the test script.

Long audio is split by the processor into chunks of at most 35 s, cut at the
quietest point of their last 5 s. By default `generate` runs on all chunks at
once, so GPU memory grows with the audio length (about 0.2 GiB per minute on
the P100). `transcribe` runs the chunks in batches instead, which caps the
memory, then decodes them together as the processor would.

`transcribe_segments` gives timestamps instead: it splits the audio on silences
into segments of at most 30 s, transcribes them in batches, and returns each
segment's start, end and text.

Both take an optional `gpu` argument: a function returning a context manager,
entered around each batch. The server passes one that holds its GPU lock, so
that other requests can run between the batches of a long one.
"""
import subprocess
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

SAMPLING_RATE = 16000
SUPPORTED_LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
MODEL_ALIASES = {
    "full": "CohereLabs/cohere-transcribe-2.0",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
}


def load_model(model_id: str, dtype: torch.dtype) -> tuple:
    """Load a processor and its model on the GPU. `model_id` can be an alias of MODEL_ALIASES."""
    model_id = MODEL_ALIASES.get(model_id, model_id)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to("cuda").eval()
    return processor, model


def load_audio(path: str) -> np.ndarray:
    """Decode any format ffmpeg reads (wav, webm, mp3, ogg...) to 16 kHz mono float32 samples.

    Raises subprocess.CalledProcessError if ffmpeg cannot read the file.
    Gaps in the timestamps, as in WebRTC recordings while a microphone sends nothing, are
    filled with silence, so that a sample's position matches its time in the recording.
    """
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
            "-af", "aresample=async=1:first_pts=0",
            "-f", "f32le", "-ac", "1", "-ar", str(SAMPLING_RATE), "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def transcribe(
    processor, model, audio: np.ndarray, language: str | None, chunk_batch_size: int, gpu=nullcontext
) -> str:
    """Transcribe 16 kHz mono samples, running at most `chunk_batch_size` chunks of 35 s at a time.

    `language=None` lets the model detect the language.
    """
    return transcribe_batch(processor, model, [audio], language, chunk_batch_size, gpu)[0]


def transcribe_batch(
    processor, model, audios: list[np.ndarray], language: str | None, chunk_batch_size: int, gpu=nullcontext
) -> list[str]:
    """Transcribe several audios, one text each, running at most `chunk_batch_size` chunks at a time."""
    inputs = processor.apply_transcription_request(audios, language=language)
    audio_chunk_index = inputs["audio_chunk_index"]
    num_chunks = len(audio_chunk_index)

    # Every tensor has one row per chunk: input_features, attention_mask, decoder_input_ids.
    tensors = {key: value for key, value in inputs.items() if key != "audio_chunk_index"}
    for key, value in tensors.items():
        if value.shape[0] != num_chunks:
            raise ValueError(f"Unexpected processor output {key!r}: {value.shape[0]} rows for {num_chunks} chunks")

    outputs = []
    for start in range(0, num_chunks, chunk_batch_size):
        # Copied to the GPU only once it is ours, so that waiting requests hold no GPU memory.
        with gpu(), torch.inference_mode():
            batch = {
                key: value[start : start + chunk_batch_size].to(
                    model.device, dtype=model.dtype if value.is_floating_point() else None
                )
                for key, value in tensors.items()
            }
            outputs.append(model.generate(**batch).cpu())
            del batch

    # Right-pad the batches' token ids to the same length, then decode them all at once so the
    # processor joins the chunks exactly as without batching. Padding is a special token, skipped.
    pad_token_id = model.generation_config.pad_token_id
    max_length = max(output.shape[1] for output in outputs)
    token_ids = torch.cat([F.pad(output, (0, max_length - output.shape[1]), value=pad_token_id) for output in outputs])
    return processor.decode(token_ids, skip_special_tokens=True, audio_chunk_index=audio_chunk_index)


# Silence splitting, on frames of 30 ms. A frame is speech when its level is above -45 dBFS and
# 15 dB above the noise floor (the 10th percentile of frame levels). For audio with almost no
# pauses, whose 10th percentile is speech, the threshold is capped 20 dB under the loud frames
# (95th percentile). Browsers' noise suppression keeps microphone tracks quiet between words.
FRAME = int(0.03 * SAMPLING_RATE)
MIN_SILENCE_S = 0.6  # shorter pauses stay inside a segment
MIN_SPEECH_S = 0.3  # shorter bursts (clicks, breaths) are dropped
PADDING_S = 0.2  # kept around speech, so word onsets and endings are not cut
MAX_SEGMENT_S = 30.0  # under the processor's 35 s, so that a segment is one chunk
SPLIT_WINDOW_S = 10.0  # a longer segment is cut at the quietest frame of its last 10 s


def split_on_silence(audio: np.ndarray) -> list[tuple[int, int]]:
    """Speech segments of 16 kHz mono samples, as (start, end) sample ranges in order."""
    num_frames = len(audio) // FRAME
    if num_frames == 0:
        return []
    frames = audio[: num_frames * FRAME].reshape(num_frames, FRAME).astype(np.float64)
    levels = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    floor, loud = np.percentile(levels, [10, 95])
    threshold = max(min(floor + 15, loud - 20), -45)
    speech = levels > threshold

    # Runs of speech frames, merged across short pauses, without the short bursts.
    min_silence = round(MIN_SILENCE_S / 0.03)
    runs = []
    for index in np.flatnonzero(speech):
        if runs and index - runs[-1][1] <= min_silence:
            runs[-1][1] = index + 1
        else:
            runs.append([index, index + 1])
    runs = [run for run in runs if (run[1] - run[0]) * 0.03 >= MIN_SPEECH_S]

    # Pad the runs, then cut those longer than MAX_SEGMENT_S at their quietest frame near the end.
    # Cut points get no padding, so that no audio is transcribed twice.
    padding = round(PADDING_S / 0.03)
    max_frames = round(MAX_SEGMENT_S / 0.03)
    window = round(SPLIT_WINDOW_S / 0.03)
    segments = []
    for start, end in runs:
        start, end = max(0, start - padding), min(num_frames, end + padding)
        while end - start > max_frames:
            cut = start + max_frames - window + int(np.argmin(levels[start + max_frames - window : start + max_frames]))
            segments.append((start, cut))
            start = cut
        segments.append((start, end))

    # The last frame's end is the end of the audio, which may hold part of a frame more.
    return [(int(start) * FRAME, len(audio) if end == num_frames else int(end) * FRAME) for start, end in segments]


def transcribe_segments(
    processor, model, audio: np.ndarray, language: str | None, chunk_batch_size: int, gpu=nullcontext
) -> list[dict]:
    """Transcribe the speech segments of 16 kHz mono samples: [{"start", "end", "text"}] in seconds.

    Segments of similar length are batched together, which keeps padding low. Segments the model
    returns no text for are left out.
    """
    segments = split_on_silence(audio)
    by_length = sorted(range(len(segments)), key=lambda i: segments[i][1] - segments[i][0])
    texts = [""] * len(segments)
    for start in range(0, len(by_length), chunk_batch_size):
        indexes = by_length[start : start + chunk_batch_size]
        batch = [audio[segments[i][0] : segments[i][1]] for i in indexes]
        for i, text in zip(indexes, transcribe_batch(processor, model, batch, language, chunk_batch_size, gpu)):
            texts[i] = text
    return [
        {"start": round(start / SAMPLING_RATE, 2), "end": round(end / SAMPLING_RATE, 2), "text": text}
        for (start, end), text in zip(segments, texts)
        if text
    ]
