#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}
export PYTHONFAULTHANDLER=1
uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1 &
API_PID=$!
streamlit run ui_app.py --server.address 0.0.0.0 --server.port ${PORT:-8501}
kill $API_PID 2>/dev/null || true
