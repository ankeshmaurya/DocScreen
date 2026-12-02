FROM node:22-alpine AS web-build
WORKDIR /workspace/web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
COPY docscreen ./docscreen
COPY configs ./configs
COPY MODEL_CARD.md ./
COPY MODELS.md ./
COPY data/demo ./data/demo
COPY --from=web-build /workspace/web/dist ./web/dist
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[ml,demo]"

EXPOSE 8000 8501
CMD ["uvicorn", "docscreen.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
