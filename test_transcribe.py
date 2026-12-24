"""Test a Cohere Transcribe 2.0 model on a GPU.

Usage: python test_transcribe.py <audio> [float16|float32] [language|auto] [full|nano|<repo>] [chunk_batch_size]
"auto" passes language=None: the model detects the language itself (without returning it).
The model is "full" (CohereLabs/cohere-transcribe-2.0, 2B, default), "nano"
(CohereLabs/cohere-transcribe-2.0-nano, 450M) or any Hugging Face repo id.
chunk_batch_size is the number of 35 s chunks transcribed at once (default 16,
about 9 minutes of audio); it caps GPU memory on long audio.
The P100 (sm_60) has no native bfloat16: load as float16 by default, and as
float32 if the output is empty or garbled (fp16 overflow).
"""
import sys
import time

import torch

from transcription import MODEL_ALIASES, SAMPLING_RATE, load_audio, load_model, transcribe

audio_path = sys.argv[1]
dtype = getattr(torch, sys.argv[2] if len(sys.argv) > 2 else "float16")
language = sys.argv[3] if len(sys.argv) > 3 else "fr"
if language == "auto":
    language = None
model_arg = sys.argv[4] if len(sys.argv) > 4 else "full"
MODEL_ID = MODEL_ALIASES.get(model_arg, model_arg)
chunk_batch_size = int(sys.argv[5]) if len(sys.argv) > 5 else 16

print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}")
print(f"capability {torch.cuda.get_device_capability(0)}, compiled archs: {torch.cuda.get_arch_list()}")

t0 = time.time()
processor, model = load_model(MODEL_ID, dtype)
print(f"Model {MODEL_ID} loaded in {time.time() - t0:.1f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated ({dtype})")

audio = load_audio(audio_path)
duration = len(audio) / SAMPLING_RATE

torch.cuda.synchronize()
t0 = time.time()
text = transcribe(processor, [model], audio, language, chunk_batch_size)
torch.cuda.synchronize()
elapsed = time.time() - t0

print(f"\nTranscribed {duration:.1f} s of audio in {elapsed:.1f} s (RTFx {duration / elapsed:.1f}), "
      f"{chunk_batch_size} chunks per batch, peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB\n")
print(text)
