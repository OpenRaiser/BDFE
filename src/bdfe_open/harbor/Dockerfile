# Reproducible Air-Gapped Base Image for BDFE Track A1 (Harbor Coding Agent)
# Build from the repository root (`release/bdfe-open/`):
#   docker build -f src/bdfe_open/harbor/Dockerfile -t bdfe-open-base:v3.1 .

FROM python:3.12.7-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      libxrender1 \
      libxext6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      numpy==1.26.4 \
      scipy==1.13.1 \
      biopython==1.84 \
      rdkit==2024.3.5

WORKDIR /workspace
RUN mkdir -p /opt/bdfe /workspace

# Repo-root-relative COPY paths (fixes broken single-directory build context)
COPY src/bdfe_open/evaluation/gates.py /opt/bdfe/gates.py
COPY src/bdfe_open/harbor/bdfe_tools.py /opt/bdfe/bdfe_tools.py

RUN printf '#!/usr/bin/env bash\nexec python3 /opt/bdfe/bdfe_tools.py "$@"\n' > /usr/local/bin/bdfe-tools \
    && chmod +x /usr/local/bin/bdfe-tools

CMD ["sleep", "infinity"]
