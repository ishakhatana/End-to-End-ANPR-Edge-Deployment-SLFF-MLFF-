# Self-contained data-analysis (EDA) image for the ANPR assignment.
# Build:  docker compose build            (or: docker build -f docker/Dockerfile -t anpr-eda .)
# Run:    docker compose run --rm eda     -> downloads data, runs EDA, writes reports/eda/
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    HF_HUB_DISABLE_TELEMETRY=1

# libgl/libglib are not needed with opencv-python-headless; keep the image slim.
WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY pyproject.toml README.md ./
COPY anpr ./anpr
COPY data_audits ./data_audits
COPY tests ./tests
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN pip install --no-deps -e . && chmod +x /usr/local/bin/entrypoint.sh \
    && useradd --create-home --uid 1000 anpr && chown -R anpr /app
USER anpr

# Data and reports live on mounted volumes so the image stays small and
# downloads are cached between runs.
VOLUME ["/app/datasets", "/app/reports"]
ENTRYPOINT ["entrypoint.sh"]
CMD ["eda"]
