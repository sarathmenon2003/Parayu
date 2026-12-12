FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=3000

WORKDIR /app

# Runtime libs for audio/media packages (sounddevice / av)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libportaudio2 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py config.py mock_store.py server.py start.py ./
COPY agents ./agents
COPY data ./data
COPY integrations ./integrations
COPY services ./services
COPY static ./static

EXPOSE 3000

CMD ["python", "start.py"]
