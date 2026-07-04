# ---------------------------------------------------------------------------
# Stage 1: builder — installs dependencies, keeps build tools out of final image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /app

# uv for fast, reproducible installs matching your local dev environment
RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# ---------------------------------------------------------------------------
# Stage 2: runtime — minimal final image, only what's needed to serve requests
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy the installed virtual environment from the builder stage —
# avoids reinstalling packages and keeps build-only tools (uv itself,
# any compilers pulled in as transitive deps) out of the final image.
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Application code
COPY api/ ./api/
COPY src/ ./src/
COPY configs/ ./configs/

# Model artifacts — baked into the image, solving the ephemeral-filesystem
# problem directly. This is WHY we're using Docker for this deployment.
COPY models/ ./models/
COPY reports/shap/pruned_feature_set.yaml ./reports/shap/pruned_feature_set.yaml
COPY mlflow.db ./mlflow.db

# Non-root user — standard container security practice, avoid running
# as root unnecessarily inside the container
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Uses $PORT if the host platform injects one (Render does this),
# falls back to 8000 for local docker run testing
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]