FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 is needed by LightGBM
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Run as a normal user with the same UID as the WSL user, so files created in the container are yours
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} dev && useradd -m -u ${UID} -g ${GID} -s /bin/bash dev

WORKDIR /workspace

# Shared dev tools (pytest, ruff, jupyterlab). Each task adds its own requirements below.
COPY requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY task2_regression/requirements.txt task2_regression/
RUN pip install -r task2_regression/requirements.txt

COPY task3_mnist/requirements.txt task3_mnist/
RUN pip install -r task3_mnist/requirements.txt

USER dev
CMD ["bash"]
