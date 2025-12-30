FROM python:3.10-slim

WORKDIR /app

# Install system dependencies (needed for compilation)
RUN apt-get update && apt-get install -y gcc libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/

# Set Python path so imports work
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default command (overridden in docker-compose)
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]