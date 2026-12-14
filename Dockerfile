# Full pipeline image for a GCP Cloud Run Job.
# Linux CPU wheels only. Metal/MPS exists on the founder Mac, not in this container.
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY bioumbrella bioumbrella
COPY config config
COPY templates templates
COPY web web
COPY scripts scripts

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e .

ENV PORT=8080
ENV PYTHONUNBUFFERED=1
EXPOSE 8080
# Service mode serves the website. The Cloud Run Job overrides the command
# with: python -m bioumbrella run --config config/liver_transplant.yaml
CMD ["python", "-m", "bioumbrella.cloudapp"]
