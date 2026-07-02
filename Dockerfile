# Use Python 3.11 slim image — smaller and faster
FROM python:3.11-slim

# Set working directory inside container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency file first (Docker caching optimization)
# If dependencies don't change, this layer is cached
COPY pyproject.toml .

# Install dependencies
RUN pip install --no-cache-dir -e ".[dev]"

# Copy source code
COPY src/ ./src/
COPY data/ ./data/
COPY scripts/ ./scripts/

# Copy environment file
COPY .env.example .env.example

# Expose the port FastAPI runs on
EXPOSE 8000

# Health check — Docker will monitor this
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Start the server
CMD ["uvicorn", "vehicle_assistant.main:app", "--host", "0.0.0.0", "--port", "8000"]