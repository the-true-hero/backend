FROM python:3.12-slim
WORKDIR /repo
COPY --from=utils-src /pyproject.toml /utils/pyproject.toml
COPY --from=utils-src /truehero/ /utils/truehero/
COPY requirements.txt ./requirements.txt
COPY requirements-dev.txt ./requirements-dev.txt
RUN pip install --no-cache-dir -e /utils -r requirements-dev.txt
COPY --from=embed-src /embed/*.py ./embed/
COPY webapp/__init__.py ./webapp/
COPY webapp/app/*.py ./webapp/app/
COPY webapp/app/index.html ./webapp/app/index.html
COPY tests/*.py ./tests/
ENV PYTHONPATH=/repo
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
