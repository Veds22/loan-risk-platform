# ---------------------------------------------------------------------------
# Stage 1: builder — installs dependencies, keeps build tools out of final image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# ---------------------------------------------------------------------------
# Stage 2: runtime — minimal final image, only what's needed to serve requests
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy the installed virtual environment from the builder stage —
# avoids reinstalling packages and keeps build-only tools out of the
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Application code
COPY api/ ./api/
COPY src/ ./src/
COPY config/ ./config/
COPY utils/ ./utils/
# ---------------------------------------------------------------------------
# Model artifacts — baked into the image at build time.
#
# KNOWN LIMITATION: mlflow.db + mlruns/ are frozen at build time. Retraining
# or re-registering a model requires rebuilding and redeploying this image —
# this is not a live-synced connection to your local MLflow instance. A real
# production setup would back MLflow with a remote tracking server + object
# storage (S3/GCS) + a proper database (Postgres), not local files at all.
# ---------------------------------------------------------------------------
COPY models/preprocessor.joblib ./models/preprocessor.joblib
COPY models/registry_export/ ./models/registry_export/
COPY reports/shap/pruned_feature_set.yaml ./reports/shap/pruned_feature_set.yaml

# Non-root user — standard container security practice
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Uses $PORT if the host platform injects one (Render does this),
# falls back to 8000 for local `docker run` testing
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]