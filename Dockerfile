FROM python:3.12-slim
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --retries 10 --timeout 180 --no-cache-dir -r /tmp/requirements.txt
COPY backend/__init__.py ./backend/
COPY backend/app/ ./backend/app/
COPY --from=utils-src /truehero/ ./truehero/
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
EXPOSE 8100
CMD ["uvicorn", "backend.app.api:app", "--host", "0.0.0.0", "--port", "8100"]
