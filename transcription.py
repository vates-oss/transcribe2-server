"""Transcription helpers shared by the server and the test script.

Long audio is split by the processor into chunks of at most 35 s, cut at the
quietest point of their last 5 s. By default `generate` runs on all chunks at
once, so GPU memory grows with the audio length (about 0.2 GiB per minute on
the P100). `transcribe` runs the chunks in batches instead, which caps the
memory, then decodes them together as the processor would.
"""
import subprocess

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
    """
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLING_RATE), "-"],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def transcribe(processor, model, audio: np.ndarray, language: str | None, chunk_batch_size: int) -> str:
    """Transcribe 16 kHz mono samples, running at most `chunk_batch_size` chunks of 35 s at a time.

    `language=None` lets the model detect the language.
    """
    inputs = processor.apply_transcription_request(audio, language=language)
    audio_chunk_index = inputs["audio_chunk_index"]
    num_chunks = len(audio_chunk_index)

    # Every tensor has one row per chunk: input_features, attention_mask, decoder_input_ids.
    tensors = {key: value for key, value in inputs.items() if key != "audio_chunk_index"}
    for key, value in tensors.items():
        if value.shape[0] != num_chunks:
            raise ValueError(f"Unexpected processor output {key!r}: {value.shape[0]} rows for {num_chunks} chunks")

    outputs = []
    for start in range(0, num_chunks, chunk_batch_size):
        batch = {
            key: value[start : start + chunk_batch_size].to(
                model.device, dtype=model.dtype if value.is_floating_point() else None
            )
            for key, value in tensors.items()
        }
        with torch.inference_mode():
            outputs.append(model.generate(**batch).cpu())

    # Right-pad the batches' token ids to the same length, then decode them all at once so the
    # processor joins the chunks exactly as without batching. Padding is a special token, skipped.
    pad_token_id = model.generation_config.pad_token_id
    max_length = max(output.shape[1] for output in outputs)
    token_ids = torch.cat([F.pad(output, (0, max_length - output.shape[1]), value=pad_token_id) for output in outputs])
    return processor.decode(token_ids, skip_special_tokens=True, audio_chunk_index=audio_chunk_index)[0]
