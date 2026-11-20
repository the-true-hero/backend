FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --retries 10 --timeout 180 -i https://pypi.tuna.tsinghua.edu.cn/simple --no-cache-dir -r /tmp/requirements.txt
COPY webapp/__init__.py ./webapp/
COPY webapp/app/ ./webapp/app/
COPY --from=utils-src /truehero/ ./truehero/
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app USER_HOST=0.0.0.0 USER_PORT=8100 WEB_FILE=/app/webapp/app/index.html
EXPOSE 8100
CMD ["uvicorn", "webapp.app.api:app", "--host", "0.0.0.0", "--port", "8100"]
