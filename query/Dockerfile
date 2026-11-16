FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir 'redis>=5,<7'
COPY *.py ./
ENV PYTHONUNBUFFERED=1 VECTOR_HOST=0.0.0.0 VECTOR_PORT=8102
EXPOSE 8102
CMD ["python", "vector_service.py"]
