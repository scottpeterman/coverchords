# bookworm on purpose: ctranslate2 4.5.0 won't load on newer glibc (same reason as sermonlib)
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 COVER_DATA=/data HF_HOME=/data/models/hf TORCH_HOME=/data/models/torch NUMBA_CACHE_DIR=/tmp/numba STEMS_PYTHON=/opt/stems/bin/python

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

# Demucs gets its own environment: PyTorch and CTranslate2 each bring their own cuDNN.
COPY requirements-stems.txt /tmp/
RUN python -m venv /opt/stems && /opt/stems/bin/pip install -r /tmp/requirements-stems.txt

COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

WORKDIR /srv
COPY app /srv/app
EXPOSE 8096
CMD ["python", "-m", "app.web"]
