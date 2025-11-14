FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install TorchServe
RUN pip install torchserve torch-model-archiver torch-workflow-archiver

# Copy application code
COPY . .

# Create model directory
RUN mkdir -p /models/torchserve /models/neural

# Create non-root user
RUN useradd -m -u 1000 bci_user && chown -R bci_user:bci_user /app
USER bci_user

# Expose ports
EXPOSE 8000 8080 8081 8082

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=5)"

# Start the application
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]