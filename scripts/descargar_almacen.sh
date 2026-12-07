#!/usr/bin/env bash
# Descarga el almacén de MLflow de la corrida entregada (release almacen-v1.1.0 del repositorio) y lo
# deja en mlflow-store/. Con él se ven en la UI exactamente los runs, versiones y alias documentados
# (v2 = run 784a681b3e4947049aa038fae7a8f86a) y se puede reconstruir la imagen credito-mlflow sin
# reentrenar. Verifica el SHA-256 antes de descomprimir.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://github.com/manuXD270516/credito-mlops/releases/download/almacen-v1.1.0/mlflow-store.tar.gz
SHA=bd5bcc9dd7e4cd26a7b035f6e2e434729d3b43c55756f2d935bda31db7a8051a
if [ -e mlflow-store ]; then echo "Ya existe mlflow-store/: movelo o borralo antes de descargar"; exit 1; fi
curl -fsSL -o mlflow-store.tar.gz "$URL"
echo "$SHA  mlflow-store.tar.gz" | sha256sum -c -
tar -xzf mlflow-store.tar.gz && rm mlflow-store.tar.gz
echo "Almacén listo en mlflow-store/ (levantalo con: bash scripts/mlflow_local.sh)"
