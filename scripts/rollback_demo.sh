#!/usr/bin/env bash
# Demostración de rollback por alias en el clúster: produccion -> v1 (baseline) y de vuelta a v2.
# El alias se mueve en el MLflow del clúster (port-forward), no en el MLflow local.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/comun.sh
NS=credito-mlops
kubectl -n $NS port-forward svc/mlflow 5001:5000 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null' EXIT
esperar_url http://127.0.0.1:5001/health 30
mover() { MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -c "from mlflow.tracking import MlflowClient; c=MlflowClient(); c.set_registered_model_alias('credito-riesgo','produccion',$1); v=c.get_model_version_by_alias('credito-riesgo','produccion'); print('alias produccion ->', v.version, v.run_id)"; }

titulo "ESTADO INICIAL"
paso "curl -s localhost:8095/info"
titulo "ROLLBACK: produccion -> versión 1 (baseline) y reinicio escalonado de la API"
paso "mover 1"
paso "kubectl -n $NS rollout restart deploy/credito-api"
kubectl -n $NS rollout status deploy/credito-api --timeout=300s
sleep 5
paso "for i in \$(seq 1 9); do curl -s localhost:8095/info | grep -o '\"version\":[0-9]*,\"run_id\":\"[^\"]*\"'; done | sort | uniq -c"
titulo "VUELTA A LA VERSIÓN 2"
paso "mover 2"
paso "kubectl -n $NS rollout restart deploy/credito-api"
kubectl -n $NS rollout status deploy/credito-api --timeout=300s
sleep 5
paso "for i in \$(seq 1 9); do curl -s localhost:8095/info | grep -o '\"version\":[0-9]*,\"run_id\":\"[^\"]*\"'; done | sort | uniq -c"
paso "kubectl -n $NS get pods"
