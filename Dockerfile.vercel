# Grok Build / Cursor Apps (Vercel container runtime) uses Dockerfile.vercel
# when present, so the full pipeline Dockerfile is never built for the website.
# Keep this file identical to Dockerfile.web.
FROM python:3.12-slim-bookworm

WORKDIR /app
COPY bioumbrella bioumbrella
COPY web web
COPY templates templates
COPY pyproject.toml README.md ./

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        stripe \
        google-cloud-storage \
        numpy \
        pandas \
        scikit-learn \
        joblib \
    && pip install --no-cache-dir --no-deps -e .

ENV PORT=8080
ENV PYTHONUNBUFFERED=1
ENV BIOUMBRELLA_PUBLIC_URL=https://bio-umbrella.apps.grok.bot
ENV BIOUMBRELLA_PRICE_GBP=499
EXPOSE 8080
CMD ["python", "-m", "bioumbrella.cloudapp"]
