FROM python:3.12-slim
WORKDIR /repo
COPY --from=utils-src /pyproject.toml /utils/pyproject.toml
COPY --from=utils-src /truehero/ /utils/truehero/
COPY requirements.txt ./requirements.txt
COPY requirements-dev.txt ./requirements-dev.txt
RUN pip install --no-cache-dir -e /utils -r requirements-dev.txt
COPY backend/__init__.py ./backend/
COPY backend/app/*.py ./backend/app/
COPY tests/*.py ./tests/
ENV PYTHONPATH=/repo
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
