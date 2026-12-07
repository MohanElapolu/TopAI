FROM python:3.13-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies without building the local project
RUN uv sync --locked --no-dev --no-install-project

# Copy application source and package metadata
COPY src/ ./src/
COPY README.md ./

# Install the local project
RUN uv sync --locked --no-dev

# Configure environment
ENV PYTHONPATH=/app/src
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]