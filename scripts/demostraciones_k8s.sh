#!/usr/bin/env bash
# Las cuatro demostraciones de la Fase 3, con salida real de kubectl y curl.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/comun.sh
NS=credito-mlops
URL=http://localhost:8095

titulo "1) TRES RÉPLICAS EN RUNNING A LA VEZ"
paso "kubectl -n $NS get deploy credito-api"
paso "kubectl -n $NS get pods -l app=credito-api -o wide"
echo "# pods Running: $(kubectl -n $NS get pods -l app=credito-api --field-selector=status.phase=Running --no-headers | wc -l)"

titulo "2) BALANCEO: PETICIONES SUCESIVAS AL SERVICE"
echo "# a) desde dentro del clúster: 30 peticiones al Service credito-api (DNS del clúster)"
kubectl -n $NS delete pod cliente --ignore-not-found >/dev/null
paso "kubectl -n $NS run cliente --image=curlimages/curl:8.11.1 --restart=Never --command -- sh -c 'for i in \$(seq 1 30); do curl -s http://credito-api:8095/info; echo; done'"
kubectl -n $NS wait --for=jsonpath='{.status.phase}'=Succeeded pod/cliente --timeout=180s >/dev/null
paso "kubectl -n $NS logs cliente | grep -o '\"pod\":\"[^\"]*\"' | sort | uniq -c"
kubectl -n $NS delete pod cliente --wait=false >/dev/null
echo "# b) desde el anfitrión por el LoadBalancer ($URL), una conexión nueva por petición"
paso "for i in \$(seq 1 15); do curl -s $URL/predict -H 'Content-Type: application/json' -d '{\"ingreso_mensual\":1800,\"deuda_actual\":1500,\"antiguedad_laboral\":4,\"monto_solicitado\":6000,\"plazo_meses\":24,\"tipo_empleo\":\"asalariado\",\"proposito\":\"consumo\"}' | grep -o '\"pod\":\"[^\"]*\"'; done | sort | uniq -c"

titulo "3) AUTORREPARACIÓN: SE BORRA UN POD Y EL SERVICIO SIGUE RESPONDIENDO"
LOG=$(mktemp); LOGP=$(mktemp)
CUERPO='{"ingreso_mensual":1800,"deuda_actual":1500,"antiguedad_laboral":4,"monto_solicitado":6000,"plazo_meses":24,"tipo_empleo":"asalariado","proposito":"consumo"}'
( fin=$((SECONDS + 45)); while [ $SECONDS -lt $fin ]; do
    curl -s -o /dev/null -m 2 -w '%{http_code}\n' $URL/health >> "$LOG"
    curl -s -o /dev/null -m 2 -w '%{http_code}\n' -X POST $URL/predict -H 'Content-Type: application/json' -d "$CUERPO" >> "$LOGP"
    sleep 0.2
  done ) &
CARGA=$!
sleep 3
VICTIMA=$(kubectl -n $NS get pods -l app=credito-api -o jsonpath='{.items[0].metadata.name}')
paso "kubectl -n $NS get pods -l app=credito-api"
paso "kubectl -n $NS delete pod $VICTIMA --wait=false"
sleep 2
paso "kubectl -n $NS get pods -l app=credito-api"
kubectl -n $NS rollout status deploy/credito-api --timeout=300s
wait $CARGA
paso "kubectl -n $NS get pods -l app=credito-api"
echo "# peticiones a /health durante la prueba (código HTTP: cantidad):"
sort "$LOG" | uniq -c
echo "# respuestas distintas de 200: $(grep -vc '^200$' "$LOG")"
echo "# inferencias POST /predict durante la prueba (código HTTP: cantidad):"
sort "$LOGP" | uniq -c
echo "# inferencias con respuesta distinta de 200: $(grep -vc '^200$' "$LOGP")"
rm -f "$LOG" "$LOGP"

titulo "4) ESCALADO: DE 3 A 5 RÉPLICAS Y DE VUELTA A 3"
paso "kubectl -n $NS scale deploy/credito-api --replicas=5"
kubectl -n $NS rollout status deploy/credito-api --timeout=300s
paso "kubectl -n $NS get deploy credito-api"
paso "kubectl -n $NS get pods -l app=credito-api"
paso "for i in \$(seq 1 25); do curl -s $URL/info | grep -o '\"pod\":\"[^\"]*\"'; done | sort | uniq -c"
paso "kubectl -n $NS scale deploy/credito-api --replicas=3"
sleep 15
paso "kubectl -n $NS get deploy credito-api"
paso "kubectl -n $NS get pods -l app=credito-api"
