# FastAPI endpoint. Build and run:
#   docker build -t selfheal-extract-api .
#   docker run -p 8000:8000 --env-file .env selfheal-extract-api
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY api/ api/
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
