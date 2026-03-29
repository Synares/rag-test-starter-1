# Build Stage
FROM python:3.11-slim as builder

WORKDIR /app

# Install system dependencies needed for native compile (e.g., numpy, faiss) if any
RUN apt-get update && apt-get install -y build-essential curl

# Install poetry
RUN pip install --no-cache-dir poetry==1.8.3

# Copy dependency files
COPY pyproject.toml ./
# If poetry.lock exists it will be copied, else it fails safely later if missing
COPY poetry.lock* ./

# Disable virtualenv creation to install directly in system site-packages
RUN poetry config virtualenvs.create false \
    && poetry install --without dev --no-root

# Runtime Stage
FROM python:3.11-slim

WORKDIR /app

# Install curl in runtime for healthcheck
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Copy site-packages and binaries from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy app code
COPY ./app ./app
COPY kb_data.txt .
COPY .env .

# Run as non-root user (security best practice)
RUN useradd -m appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
