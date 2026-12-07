#!/usr/bin/env bash
# Modo de falla: el registro de MLflow del clúster se cae. Los pods que ya cargaron el modelo siguen
# sirviendo; un pod nuevo no puede cargarlo y queda fuera del Service (0/1) sin cortar el servicio;
# al volver MLflow, todo se recupera. MLflow se restaura pase lo que pase (trap).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/comun.sh
NS=credito-mlops
URL=http://localhost:8095
CUERPO='{"ingreso_mensual":1800,"deuda_actual":1500,"antiguedad_laboral":4,"monto_solicitado":6000,"plazo_meses":24,"tipo_empleo":"asalariado","proposito":"consumo"}'
trap 'kubectl -n $NS scale deploy/mlflow --replicas=1 >/dev/null 2>&1' EXIT
inferencias() {
  echo "# $1 POST /predict (código HTTP: cantidad):"
  for i in $(seq 1 $1); do curl -s -o /dev/null -m 3 -w '%{http_code}\n' -X POST $URL/predict -H 'Content-Type: application/json' -d "$CUERPO"; sleep 0.2; done | sort | uniq -c
}

titulo "0) ESTADO INICIAL"
paso "kubectl -n $NS get pods"
paso "curl -s $URL/info"

titulo "1) SE CAE MLFLOW (0 réplicas)"
paso "kubectl -n $NS scale deploy/mlflow --replicas=0"
kubectl -n $NS wait --for=delete pod -l app=mlflow --timeout=120s >/dev/null
paso "kubectl -n $NS get pods"

titulo "2) LAS RÉPLICAS QUE YA TIENEN EL MODELO EN MEMORIA SIGUEN SIRVIENDO"
inferencias 20

titulo "3) UN POD NUEVO NO PUEDE CARGAR EL MODELO Y QUEDA FUERA DEL SERVICE"
VICTIMA=$(kubectl -n $NS get pods -l app=credito-api -o jsonpath='{.items[0].metadata.name}')
paso "kubectl -n $NS delete pod $VICTIMA --wait=false"
sleep 25
paso "kubectl -n $NS get pods -l app=credito-api"
NUEVO=$(kubectl -n $NS get pods -l app=credito-api --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
paso "kubectl -n $NS logs $NUEVO --tail=4"
paso "kubectl -n $NS get endpoints credito-api"
inferencias 20

titulo "4) VUELVE MLFLOW Y EL POD NUEVO SE RECUPERA"
paso "kubectl -n $NS scale deploy/mlflow --replicas=1"
kubectl -n $NS rollout status deploy/mlflow --timeout=300s
kubectl -n $NS rollout status deploy/credito-api --timeout=300s
kubectl -n $NS wait --for=condition=Ready pod -l app=credito-api --timeout=300s >/dev/null
paso "kubectl -n $NS get pods"
paso "for i in \$(seq 1 15); do curl -s $URL/info | grep -o '\"version\":[0-9]*'; done | sort | uniq -c"
