# Claude sandbox notes - coverchords

- No GPU and no Docker daemon. Run everything with `DEVICE=cpu`. PyPI, download.pytorch.org and the Demucs and Whisper models on Hugging Face were all reachable (Dec 2026).
- Match the image with two Python 3.12 environments:
  - `uv venv --python 3.12 /tmp/v1 && uv pip install --python /tmp/v1/bin/python -r requirements.txt`
  - `/tmp/v2` for Demucs: install `torch==2.8.0+cpu` from the PyTorch cpu index, then the non-torch, non-nvidia lines of `requirements-stems.txt`
- Env: `export COVER_DATA=/tmp/cl DEVICE=cpu STEMS_PYTHON=/tmp/v2/bin/python`
- Web: `/tmp/v1/bin/python -m app.web` (port 8096). Templates are cached, so restart after edits.
- Worker: `/tmp/v1/bin/python -m app.worker --once`. About 4 minutes for a 2-minute song. Whisper large-v3 needs about 4 GB of RAM, so don't load it twice.
- Upload: `curl -T song.mp3 "http://127.0.0.1:8096/api/upload?name=song.mp3"`
- Tests: `python -m unittest tests.test_sheet` (instant) and `python -m tests.test_chords` (1 minute, synthesized songs with known chords)
- Free sample with vocals: `librosa.example("fishin", hq=True)`
- Jinja reads `{` followed by `#` as a comment. In inline CSS write `{ #id`.
- Whisper on singing: use the vocal stem, `vad_filter=False`, no prompt. With sermonlib's settings on a full mix it only repeats the prompt.
- requirements files are fully pinned on purpose. Demucs 4.1.0 doesn't declare numpy on Linux.
- `requirements-local.txt` and `run-local.sh` are the no-Docker path. Tested on Python 3.13 and 3.14 with one environment.
- faster-whisper 1.2.1 can't open files itself with current PyAV (`metadata_errors`), so `lyrics.py` decodes with ffmpeg and passes samples.
