FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY apps/demo/requirements.txt /app/apps/demo/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/apps/demo/requirements.txt
COPY apps/demo /app/apps/demo
COPY apps/m3_scores.py /app/apps/m3_scores.py
ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "/app/apps/demo/app.py"]
