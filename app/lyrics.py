"""Lyrics step, run as its own process so its GPU memory is freed on exit.

    python -m app.lyrics VOCALS OUT.json

Whisper settings differ from speech on purpose: voice detection drops singing, a prompt gets echoed back
over instrumentals, and conditioning on earlier text makes choruses loop.
"""
import json
import os
import sys

import numpy as np

from .chords import decode

RATE = 16000


def transcribe(audio, device, compute):
    from faster_whisper import WhisperModel
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "large-v3"), device=device, compute_type=compute,
                         download_root=os.environ.get("WHISPER_CACHE"))
    segs, _ = model.transcribe(audio, language=os.environ.get("LANGUAGE") or None, beam_size=5, word_timestamps=True,
                               vad_filter=False, condition_on_previous_text=False)
    total, words = len(audio) / RATE, []
    for i, s in enumerate(segs):
        words += [[round(w.start, 2), round(w.end, 2), w.word.strip(), round(w.probability, 2), i] for w in s.words]
        print(f"PROGRESS {min(99, 100 * s.end / total):.0f}", flush=True)
    return words


def audible(words, audio):
    """Drop words Whisper imagined where the vocal stem is silent."""
    hop = RATE // 20
    level = np.sqrt(np.mean(audio[:len(audio) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    floor = .04 * np.percentile(level, 95)
    return [w for w in words if level[int(w[0] * 20):int(w[1] * 20) + 1].max(initial=0) > floor]


def main():
    audio = decode(sys.argv[1], RATE)
    device = os.environ.get("DEVICE", "cuda")
    compute = os.environ.get("COMPUTE_TYPE") or ("float16" if device == "cuda" else "int8")
    try:
        words = transcribe(audio, device, compute)
    except RuntimeError as e:
        if device != "cuda" or "memory" not in str(e).lower():
            raise
        print("GPU memory is tight; retrying with int8_float16", flush=True)
        words = transcribe(audio, device, "int8_float16")
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(audible(words, audio), f)


if __name__ == "__main__":
    main()
