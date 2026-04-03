# ─────────────────────────────────────────────────────────────
# Fraud Detection System — Docker Image
# ─────────────────────────────────────────────────────────────
# Build:
#   docker build -t fraud-detection .
#
# Run API:
#   docker run -p 8000:8000 --env-file .env fraud-detection api
#
# Run Dashboard:
#   docker run -p 8501:8501 --env-file .env fraud-detection dashboard
#
# Run Full Pipeline:
#   docker run fraud-detection pipeline
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Build-time metadata
LABEL maintainer="fraud-detection-system"
LABEL description="End-to-End Credit Card Fraud Detection System"
LABEL version="1.0.0"

# Env
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy project
COPY . .

# Create runtime directories
RUN mkdir -p data models/saved outputs logs

# Expose ports
EXPOSE 8000 8501

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Entrypoint script
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["api"]
