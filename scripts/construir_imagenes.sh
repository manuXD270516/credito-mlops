#!/usr/bin/env bash
# Construye las dos imágenes (API y servidor de MLflow con el almacén del proyecto).
set -euo pipefail
cd "$(dirname "$0")/.."
test -f mlflow-store/mlflow.db || { echo "Falta mlflow-store/: ejecutá primero el entrenamiento"; exit 1; }
docker build -f docker/api.Dockerfile -t credito-api:1.0.0 .
docker build -f docker/mlflow.Dockerfile -t credito-mlflow:1.0.0 .
