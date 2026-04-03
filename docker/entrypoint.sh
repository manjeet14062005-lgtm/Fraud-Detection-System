#!/bin/bash
# docker/entrypoint.sh
# ────────────────────
# Routes container startup to the correct service.
#
# Usage:
#   /entrypoint.sh api        — start FastAPI server (default)
#   /entrypoint.sh dashboard  — start Streamlit dashboard
#   /entrypoint.sh pipeline   — run full training pipeline
#   /entrypoint.sh test       — run pytest suite
#   /entrypoint.sh shell      — bash shell (debug)

set -e

SERVICE=${1:-api}

echo "========================================"
echo "  Fraud Detection System"
echo "  Service: $SERVICE"
echo "========================================"

case "$SERVICE" in
  api)
    echo "Starting FastAPI server on port 8000..."
    exec uvicorn api.app:app \
      --host 0.0.0.0 \
      --port 8000 \
      --workers 2 \
      --log-level info
    ;;

  dashboard)
    echo "Starting Streamlit dashboard on port 8501..."
    exec streamlit run dashboard/streamlit_app.py \
      --server.port 8501 \
      --server.address 0.0.0.0 \
      --server.headless true \
      --browser.gatherUsageStats false
    ;;

  pipeline)
    echo "Running full training pipeline..."
    exec python main.py "$@"
    ;;

  pipeline-quick)
    echo "Running quick training pipeline..."
    exec python main.py --quick --no-eda
    ;;

  test)
    echo "Running test suite..."
    exec pytest tests/ -v --tb=short
    ;;

  shell)
    echo "Starting bash shell..."
    exec /bin/bash
    ;;

  *)
    echo "Unknown service: $SERVICE"
    echo "Valid options: api | dashboard | pipeline | pipeline-quick | test | shell"
    exit 1
    ;;
esac
