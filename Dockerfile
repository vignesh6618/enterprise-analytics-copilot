FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
RUN python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("all-MiniLM-L6-v2")'
COPY backend/ ./backend
COPY frontend/ ./frontend
ENV COPILOT_DATA_DIR=/data
VOLUME ["/data"]
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK CMD python -c 'import urllib.request; urllib.request.urlopen("http://localhost:8000/api/health")'
CMD ["sh", "-c", "python -m app.db.seed_data_if_missing && uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1"]
