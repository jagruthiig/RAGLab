FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/raglab

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY streamlit_app.py ./streamlit_app.py
COPY scripts ./scripts
COPY data/benchmark ./data/benchmark

RUN pip install -e ".[api,dashboard,generation]" \
    && useradd --create-home --uid 10001 raglab \
    && mkdir -p /app/data/uploads /app/reports/experiments /app/backups \
    && chown -R raglab:raglab /app/data /app/reports /app/backups /home/raglab

USER 10001:10001

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"

CMD ["uvicorn", "raglab.api:app", "--host", "0.0.0.0", "--port", "8000"]
