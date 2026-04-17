FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt pyproject.toml dvc.yaml dvc.lock params.yaml ./
COPY src ./src
COPY data ./data

RUN pip install --upgrade pip && pip install -r requirements.txt

CMD ["dvc", "repro"]
