FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir '.[serve]' \
    && ml-lab train --output-dir /app/runs/digits-mlp --seed 42 --epochs 30 \
    && useradd --system --uid 10001 app
USER app
ENV ML_RUN_DIR=/app/runs/digits-mlp
EXPOSE 8000
CMD ["uvicorn", "ml_systems_lab.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
