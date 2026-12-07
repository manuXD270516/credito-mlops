#!/usr/bin/env bash
# Fase 3: carga las imágenes en el nodo de Docker Desktop (clúster kind) y aplica los manifiestos.
set -euo pipefail
cd "$(dirname "$0")/.."
NODO="${NODO:-desktop-control-plane}"
for img in credito-mlflow:1.1.0 credito-api:1.1.0; do
  echo "Cargando $img en el nodo $NODO"
  docker save "$img" | docker exec -i "$NODO" ctr -n k8s.io images import - >/dev/null
done
kubectl apply -f k8s/
kubectl -n credito-mlops rollout status deploy/mlflow --timeout=300s
kubectl -n credito-mlops rollout status deploy/credito-api --timeout=600s
kubectl -n credito-mlops get deploy,svc,pods -o wide
