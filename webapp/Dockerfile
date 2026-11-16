FROM python:3.12-slim
WORKDIR /app
RUN pip install --retries 10 --timeout 180 -i https://pypi.tuna.tsinghua.edu.cn/simple --no-cache-dir 'fastapi>=0.115,<1' 'uvicorn[standard]>=0.30,<1' python-multipart 'boto3>=1.34,<2' 'redis>=5,<7'
COPY app/ ./
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app USER_HOST=0.0.0.0 USER_PORT=8100 WEB_FILE=/app/index.html
EXPOSE 8100
CMD ["uvicorn", "user_service:app", "--host", "0.0.0.0", "--port", "8100"]
