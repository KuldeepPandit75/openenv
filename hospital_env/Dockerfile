FROM python:3.10-slim

WORKDIR /app

# Install git (required for git+https dependencies)
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy source code
COPY . .

# Expose port
EXPOSE 7860

# Run FastAPI app
CMD ["python", "app.py"]
