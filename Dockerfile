FROM python:3.11-slim

WORKDIR /app

# Install system deps for psycopg2 and lightgbm
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libpq-dev gcc libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create directories for model artifacts and data
RUN mkdir -p /app/model_artifacts /app/data

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
