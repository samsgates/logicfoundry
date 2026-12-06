FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LF_DATA=/data
RUN apt-get update && apt-get install -y --no-install-recommends libreoffice-writer tesseract-ocr-eng fonts-dejavu-core libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
RUN useradd --create-home --uid 10001 foundry && mkdir /data && chown foundry /data
COPY --chown=foundry:foundry . /app
USER foundry
CMD ["uvicorn","logicfoundry.app:app","--host","0.0.0.0","--port","8080"]

