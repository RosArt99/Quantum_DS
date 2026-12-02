FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Run as a normal user with the same UID as the WSL user, so files created in the container are yours
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} dev && useradd -m -u ${UID} -g ${GID} -s /bin/bash dev

WORKDIR /workspace

# Shared dev tools (pytest, ruff, jupyterlab). Each task adds its own requirements below.
COPY requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

USER dev
CMD ["bash"]
