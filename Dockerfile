# syntax=docker/dockerfile:1
FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    PYTHONFAULTHANDLER=1 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential wget curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt
COPY . .
EXPOSE 8000 8501
CMD ["sh","-lc","uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1 & exec streamlit run ui_app.py --server.address 0.0.0.0 --server.port ${PORT:-8501}"]
