FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ASA_WORK_ROOT=/work
WORKDIR /app
COPY modules/m2/src/asa_m2/resources /app/modules/m2/src/asa_m2/resources
COPY modules/m4 /app/modules/m4
COPY apps/services /app/apps/services
RUN python -m pip install --no-cache-dir -r /app/modules/m4/requirements-ci.txt \
    && python -m pip install --no-cache-dir -e /app/modules/m4 --no-deps \
    && python -m pip install --no-cache-dir -r /app/apps/services/requirements.txt
RUN mkdir -p /work
EXPOSE 8000
CMD ["uvicorn", "apps.services.m4_api:app", "--app-dir", "/app", "--host", "0.0.0.0", "--port", "8000"]
