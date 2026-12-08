FROM condaforge/miniforge3:24.11.3-0

COPY environment-mfa.yml /tmp/environment-mfa.yml
RUN conda env create -f /tmp/environment-mfa.yml -y \
    && conda create -y -n asa-m2 python=3.12 pip \
    && conda clean -afy
# The M2 Python dependencies and MFA/Kaldi runtime stay in separate Conda envs.
ENV PATH=/opt/conda/envs/asa-m2/bin:/opt/conda/envs/asa-mfa/bin:$PATH
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY modules/m2 /app/modules/m2
COPY apps/services /app/apps/services
RUN /opt/conda/envs/asa-m2/bin/python -m pip install --no-cache-dir -r /app/modules/m2/requirements.txt \
    && /opt/conda/envs/asa-m2/bin/python -m pip install --no-cache-dir -e /app/modules/m2 --no-deps \
    && /opt/conda/envs/asa-m2/bin/python -m pip install --no-cache-dir -r /app/apps/services/requirements.txt

ENV ASA_WORK_ROOT=/work
ENV MFA_ROOT_DIR=/models/mfa
RUN mkdir -p /work /models/mfa
EXPOSE 8000
CMD ["/opt/conda/envs/asa-m2/bin/uvicorn", "apps.services.m2_api:app", "--host", "0.0.0.0", "--port", "8000"]
