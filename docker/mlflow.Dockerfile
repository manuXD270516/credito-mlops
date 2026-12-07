# Servidor de MLflow (tracking + Model Registry + proxy de artefactos) con el almacén del proyecto.
# Contexto de construcción: la raíz del repositorio (requiere mlflow-store/ generado por el entrenamiento).
FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
WORKDIR /mlflow
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY mlflow-store/ /mlflow/
RUN useradd --create-home --uid 10001 mlflow && chown -R mlflow /mlflow
USER mlflow
EXPOSE 5000
# --allowed-hosts: nombres con los que se llega dentro del clúster y por port-forward.
# Un worker y sin ejecución de jobs (MLflow levanta una decena de consumidores huey, ~2 GiB, que este proyecto no usa).
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/mlartifacts", "--serve-artifacts", \
     "--allowed-hosts", "mlflow*,localhost*,127.0.0.1*", "--workers", "1"]
