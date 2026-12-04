# Quantum — Data Science Engineer test task

[![CI](https://github.com/RosArt99/Quantum_DS/actions/workflows/ci.yml/badge.svg)](https://github.com/RosArt99/Quantum_DS/actions/workflows/ci.yml)

## Tasks

- [Task 1: Counting islands](task1_islands)
- [Task 2: Regression on tabular data](task2_regression)
- [Task 3: MNIST classifier (OOP)](task3_mnist)

## Setup (Docker)

Everything runs in one container. Task 2 data goes into `task2_regression/data/` (read-only inside the container).

```bash
docker compose build
```

Start Jupyter Lab at http://127.0.0.1:8888 (the token is printed in the log):

```bash
docker compose up
```

Open a shell in the container:

```bash
docker compose run --rm dev bash
```

## Checks

The same checks run in CI on every push and pull request:

```bash
docker compose run --rm -T dev bash -c "ruff check . && ruff format --check . && pytest"
```
