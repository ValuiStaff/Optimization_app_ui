
VRPTW one-folder (guarded) — Streamlit UI + FastAPI worker
==========================================================
- Guarded VRPTW: each solve runs in a child process with a hard timeout; API stays alive.
- UI health check before heavy calls.

Local:
------
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
./run_local.sh

Docker:
-------
docker build -t vrptw-onefolder-guarded .
docker run --rm -it -p 8501:8501 -p 8000:8000 -e GOOGLE_API_KEY=YOUR_GOOGLE_API_KEY vrptw-onefolder-guarded
