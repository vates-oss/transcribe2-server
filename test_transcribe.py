"""Test a Cohere Transcribe 2.0 model on a GPU.

Usage: python test_transcribe.py <audio> [float16|float32] [language|auto] [full|nano|<repo>]
"auto" passes language=None: the model detects the language itself (without returning it).
The model is "full" (CohereLabs/cohere-transcribe-2.0, 2B, default), "nano"
(CohereLabs/cohere-transcribe-2.0-nano, 450M) or any Hugging Face repo id.
The P100 (sm_60) has no native bfloat16: load as float16 by default, and as
float32 if the output is empty or garbled (fp16 overflow).
"""
import sys
import time

import librosa
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ALIASES = {
    "full": "CohereLabs/cohere-transcribe-2.0",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
}

audio = sys.argv[1]
dtype = getattr(torch, sys.argv[2] if len(sys.argv) > 2 else "float16")
language = sys.argv[3] if len(sys.argv) > 3 else "fr"
if language == "auto":
    language = None
model_arg = sys.argv[4] if len(sys.argv) > 4 else "full"
MODEL_ID = MODEL_ALIASES.get(model_arg, model_arg)

print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}")
print(f"capability {torch.cuda.get_device_capability(0)}, compiled archs: {torch.cuda.get_arch_list()}")

t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, dtype=dtype).to("cuda").eval()
print(f"Model {MODEL_ID} loaded in {time.time() - t0:.1f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated ({dtype})")

duration = librosa.get_duration(path=audio)
inputs = processor.apply_transcription_request(audio, language=language).to(model.device, dtype=model.dtype)

torch.cuda.synchronize()
t0 = time.time()
with torch.inference_mode():
    outputs = model.generate(**inputs)
torch.cuda.synchronize()
elapsed = time.time() - t0

text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
print(f"\nTranscribed {duration:.1f} s of audio in {elapsed:.1f} s (RTFx {duration / elapsed:.1f}), "
      f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB\n")
print(text)
