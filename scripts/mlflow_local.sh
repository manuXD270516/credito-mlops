#!/usr/bin/env bash
# Servidor de MLflow local: metadatos en SQLite y artefactos servidos por proxy (URI mlflow-artifacts:),
# para que el mismo almacén funcione después dentro del clúster.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p mlflow-store
exec mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///mlflow-store/mlflow.db \
  --artifacts-destination ./mlflow-store/mlartifacts --serve-artifacts
