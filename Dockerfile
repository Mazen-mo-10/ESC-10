FROM python:3.11-slim

WORKDIR /app

# system libs needed by librosa / soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# train the models at build time so the container starts ready
RUN python -m src.pipeline

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
