FROM python:3.12-slim-bookworm

ARG TORCH_VERSION=2.11.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ASA_M2_ROOT=/app/modules/m2 \
    ASA_M4_ROOT=/app/modules/m4 \
    ASA_WORK_ROOT=/work \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY modules/m2/src/asa_m2/resources /app/modules/m2/src/asa_m2/resources
COPY modules/m4/src/asa_m4/resources /app/modules/m4/src/asa_m4/resources
COPY modules/m3 /app/modules/m3
COPY apps/services /app/apps/services
COPY apps/m3_scores.py /app/apps/m3_scores.py
RUN python -m pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} "torch==${TORCH_VERSION}" \
    && python -m pip install --no-cache-dir -r /app/modules/m3/requirements-ci.txt \
    && python -m pip install --no-cache-dir -e /app/modules/m3 --no-deps \
    && python -m pip install --no-cache-dir -r /app/apps/services/requirements.txt
RUN mkdir -p /work /models/ctc
WORKDIR /app/modules/m3
EXPOSE 8000
CMD ["uvicorn", "apps.services.m3_api:app", "--app-dir", "/app", "--host", "0.0.0.0", "--port", "8000"]
