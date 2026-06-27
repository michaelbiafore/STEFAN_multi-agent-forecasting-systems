# One image for the whole workshop: the aia-forecaster system (dashboard on
# 8501) and the notebooks (Jupyter Lab on 8888), in a single environment.
#   docker compose up        # starts both services
# or run one directly:
#   docker build -t forecasting-agents .
#   docker run -p 8888:8888 forecasting-agents                         # notebooks
#   docker run -p 8501:8501 forecasting-agents aia serve --host 0.0.0.0 --port 8501
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first (better layer caching): the package plus the notebooks extra
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -U pip && pip install ".[notebooks]"

# The rest of the workshop: config, notebooks, fixtures, docs, tests
COPY . .

# Pre-load the offline fixtures so the dashboard shows real forecasts immediately
RUN mkdir -p var && python -c "import zipfile; zipfile.ZipFile('dist/workshop-fixtures.zip').extractall('var')"

EXPOSE 8501 8888

# Default to Jupyter Lab (the notebooks are the run-heavy part); the dashboard
# runs from the same image via docker-compose or an explicit `aia serve`.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--allow-root", "--NotebookApp.token=", "--NotebookApp.password=", \
     "--notebook-dir=/app"]
