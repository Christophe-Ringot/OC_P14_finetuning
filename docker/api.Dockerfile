# Image de l'API de triage : FastAPI + tokenizer seulement, le modele est servi par vLLM.
FROM python:3.12-slim

# Rattache le package GHCR au depot : la CI peut le publier avec son jeton, et il herite de la visibilite.
LABEL org.opencontainers.image.source="https://github.com/Christophe-Ringot/OC_P14_finetuning" \
      org.opencontainers.image.description="API de triage CHSA (POC) : FastAPI, le modele est servi par vLLM"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY docker/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Seul le package triage est copie (decision_rule.json inclus) ; aucune dependance d'entrainement.
COPY src/triage ./src/triage

# Utilisateur sans droits root pour l'execution.
RUN useradd --create-home api && mkdir -p /app/logs && chown api /app/logs
USER api

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "triage.api", "--host", "0.0.0.0", "--port", "8000"]
