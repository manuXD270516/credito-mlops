# Servicio de inferencia: FastAPI + modelo cargado desde el Model Registry de MLflow (alias produccion).
# Contexto de construcción: la raíz del repositorio.
FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

# Dependencias fijadas por versión (incluida mlflow==3.18.0); capa aparte para aprovechar la caché.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY credito/ credito/
COPY api/ api/
RUN useradd --create-home --uid 10001 app
USER app

# El modelo se resuelve por referencia en el registro, no por una ruta de archivo.
ENV MLFLOW_TRACKING_URI=http://mlflow:5000 MODELO_NOMBRE=credito-riesgo MODELO_ALIAS=produccion
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
