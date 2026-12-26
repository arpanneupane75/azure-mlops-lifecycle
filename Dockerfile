
FROM python:3.12-slim

WORKDIR /app

# Install only API serving dependencies
COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

# Copy application code and exported model
COPY src/ ./src/
COPY model/ ./model/

# Expose FastAPI port
EXPOSE 8000

# Start the API
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
