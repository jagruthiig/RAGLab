FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY streamlit_app.py ./streamlit_app.py
COPY data/benchmark ./data/benchmark

RUN pip install --upgrade pip && pip install -e ".[api,dashboard]"

EXPOSE 8000

CMD ["uvicorn", "raglab.api:app", "--host", "0.0.0.0", "--port", "8000"]
