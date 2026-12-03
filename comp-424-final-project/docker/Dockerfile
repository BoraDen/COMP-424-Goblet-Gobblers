# Linux test environment for the agent: Python 3.11 + the pinned packages of requirements.txt.
# The repo is mounted at /work at run time (see gg.sh), so code changes need no rebuild.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends time && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 matplotlib==3.8.4
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /work
