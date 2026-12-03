# One image for the producer and the scorer: pinned deps, the code and the trained model.
FROM python:3.13.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY models/ models/
COPY stream_sessions.csv .

RUN useradd --no-create-home app
USER app

CMD ["python", "-m", "src.scorer"]
