#!/usr/bin/env bash
# Demostración de rollback por alias en el clúster: produccion -> v1 (baseline) y de vuelta a v2.
# El alias se mueve en el MLflow del clúster (port-forward), no en el MLflow local. Durante cada reinicio
# escalonado se mandan inferencias continuas para medir si el servicio se corta, y al final de cada fase
# se verifica que todas las réplicas sirvan la misma versión (sin versiones mezcladas detrás del Service).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/comun.sh
NS=credito-mlops
URL=http://localhost:8095
CUERPO='{"ingreso_mensual":1800,"deuda_actual":1500,"antiguedad_laboral":4,"monto_solicitado":6000,"plazo_meses":24,"tipo_empleo":"asalariado","proposito":"consumo"}'
kubectl -n $NS port-forward svc/mlflow 5001:5000 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null' EXIT
esperar_url http://127.0.0.1:5001/health 30
mover() { MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -c "from mlflow.tracking import MlflowClient; c=MlflowClient(); c.set_registered_model_alias('credito-riesgo','produccion',$1); v=c.get_model_version_by_alias('credito-riesgo','produccion'); print('alias produccion ->', v.version, v.run_id)"; }

reinicio_con_carga() {
  local log; log=$(mktemp)
  ( while :; do curl -s -o /dev/null -m 2 -w '%{http_code}\n' -X POST $URL/predict -H 'Content-Type: application/json' -d "$CUERPO" >> "$log"; sleep 0.2; done ) &
  local carga=$!
  paso "kubectl -n $NS rollout restart deploy/credito-api"
  kubectl -n $NS rollout status deploy/credito-api --timeout=300s
  sleep 8   # cubre el preStop (5 s) de los pods que terminan
  kill $carga 2>/dev/null; wait $carga 2>/dev/null
  echo "# inferencias POST /predict durante el reinicio escalonado (código HTTP: cantidad):"
  sort "$log" | uniq -c
  echo "# respuestas distintas de 200: $(grep -vc '^200$' "$log")"
  rm -f "$log"
}

versiones() {
  echo "# versión y run que sirve cada pod (30 consultas a /info):"
  for i in $(seq 1 30); do curl -s $URL/info | grep -o '"version":[0-9]*,"run_id":"[^"]*","tracking_uri":"[^"]*","pod":"[^"]*"' | sed 's/"tracking_uri":"[^"]*",//'; done | sort | uniq -c
  echo "# versiones distintas sirviendo a la vez: $(for i in $(seq 1 30); do curl -s $URL/info | grep -o '"version":[0-9]*'; done | sort -u | wc -l)"
}

titulo "ESTADO INICIAL"
versiones
titulo "ROLLBACK: produccion -> versión 1 (baseline) y reinicio escalonado de la API"
paso "mover 1"
reinicio_con_carga
versiones
titulo "VUELTA A LA VERSIÓN 2"
paso "mover 2"
reinicio_con_carga
versiones
paso "kubectl -n $NS get pods"
