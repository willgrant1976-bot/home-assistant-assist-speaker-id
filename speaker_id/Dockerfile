# One image for a standalone container (e.g. next to Whisper) and for the Home Assistant add-on.
# Debian (glibc), because sherpa-onnx has no musl wheels (HA base images are Alpine).
# A fixed FROM, no BUILD_FROM / build.yaml: Supervisor 2026.04+ builds apps from the Dockerfile alone
# and may pass its own Alpine base image (no pip) in BUILD_FROM (issue #2).
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPEAKER_ID_MODELS=/models

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# model baked into the image - no download on first start
# and checked against its SHA-256 (the build fails on a corrupted or tampered download);
# another MODEL needs its own MODEL_SHA256 (and the same in embedder.py, or it isn't verified)
ARG MODEL=3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
ARG MODEL_SHA256=53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b
ADD https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/${MODEL} /models/${MODEL}
RUN echo "${MODEL_SHA256}  /models/${MODEL}" | sha256sum -c -

COPY wyoming_speaker_id /app/wyoming_speaker_id
WORKDIR /app

EXPOSE 10350 10351
ENTRYPOINT ["python", "-m", "wyoming_speaker_id"]
