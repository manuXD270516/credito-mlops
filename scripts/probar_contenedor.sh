#!/usr/bin/env bash
# Fase 2: el servicio corre en contenedores, sin nada instalado en el anfitrión, y responde inferencias.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/comun.sh
trap 'docker rm -f credito-api-prueba mlflow >/dev/null 2>&1 || true; docker network rm credito-net >/dev/null 2>&1 || true' EXIT
titulo "IMÁGENES"
paso "docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | grep -E '^credito-(api|mlflow):1.1.0 '"
paso "docker run --rm credito-api:1.1.0 pip show mlflow scikit-learn fastapi | grep -E '^(Name|Version)'"
titulo "LEVANTAR MLFLOW Y LA API EN UNA RED DE DOCKER"
paso "docker network create credito-net"
paso "docker run -d --name mlflow --network credito-net credito-mlflow:1.1.0"
paso "docker run -d --name credito-api-prueba --network credito-net -p 8001:8000 -e MLFLOW_TRACKING_URI=http://mlflow:5000 credito-api:1.1.0"
esperar_url http://127.0.0.1:8001/health 180
paso "curl -s http://127.0.0.1:8001/health"
paso "curl -s http://127.0.0.1:8001/info"
paso "curl -s -X POST http://127.0.0.1:8001/predict -H 'Content-Type: application/json' -d '{\"ingreso_mensual\":1800,\"deuda_actual\":1500,\"antiguedad_laboral\":4,\"monto_solicitado\":6000,\"plazo_meses\":24,\"tipo_empleo\":\"asalariado\",\"proposito\":\"consumo\"}'"
paso "curl -s -X POST http://127.0.0.1:8001/predict -H 'Content-Type: application/json' -d '{\"ingreso_mensual\":700,\"deuda_actual\":6000,\"antiguedad_laboral\":0.5,\"monto_solicitado\":15000,\"plazo_meses\":12,\"tipo_empleo\":\"informal\",\"proposito\":\"consumo\"}'"
paso "curl -s -o /dev/null -w 'HTTP %{http_code} (entrada invalida)\n' -X POST http://127.0.0.1:8001/predict -H 'Content-Type: application/json' -d '{\"ingreso_mensual\":-5}'"
sleep 20
paso "docker inspect --format '{{.State.Health.Status}}' credito-api-prueba"
paso "docker logs credito-api-prueba 2>&1 | grep 'modelo cargado'"
