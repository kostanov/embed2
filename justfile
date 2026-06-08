default:
    @just --list

qdrant:
    docker compose up -d

test:
    uv run test.py

lint:
    uv run ruff check .

fix:
    uv run ruff check --fix .

format:
    uv run ruff format .
