#!/usr/bin/env bash
# Fase 4 (data drift): genera dos lotes de producción y corre la prueba sobre cada uno.
# Verde con datos del mismo origen; rojo con datos derivados (escenario de recesión).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/comun.sh
python - <<'PY'
from credito.datos import generar
generar(500, 101).drop(columns="moroso").to_csv("datos/lote_mismo_origen.csv", index=False)
generar(500, 202, deriva_datos=True).drop(columns="moroso").to_csv("datos/lote_derivado.csv", index=False)
print("lotes generados: datos/lote_mismo_origen.csv, datos/lote_derivado.csv (500 filas, sin etiqueta)")
PY
titulo "LOTE DEL MISMO ORIGEN (esperado: verde)"
paso "LOTE=datos/lote_mismo_origen.csv python -m pytest -q tests/test_data_drift.py::test_lote_sin_data_drift -p no:cacheprovider"
titulo "LOTE DERIVADO (esperado: rojo)"
paso "LOTE=datos/lote_derivado.csv python -m pytest -q tests/test_data_drift.py::test_lote_sin_data_drift -p no:cacheprovider"
titulo "DETALLE DEL LOTE DERIVADO"
paso "python -m credito.drift --lote datos/lote_derivado.csv"
titulo "CALIBRACIÓN DE UMBRALES (200 lotes del mismo origen y 200 derivados)"
paso "python -m credito.drift --calibrar"
