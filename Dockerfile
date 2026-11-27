# Small official Python 3.12 image
FROM python:3.12-slim

WORKDIR /app

# Don't write .pyc files; print logs immediately (needed for JSON logs)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 1. Install libraries FIRST - Docker caches this layer, so changing our
#    code later does not re-install everything
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Then copy our code and the champion model
COPY app/ ./app/
COPY src/ ./src/
COPY models/model.joblib ./models/model.joblib

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
