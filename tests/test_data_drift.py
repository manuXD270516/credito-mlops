"""Pruebas de data drift.

`test_lote_sin_data_drift` es la prueba operativa sobre el lote de producción, que se elige con la
variable de entorno LOTE (por defecto, un lote del mismo origen que el entrenamiento). Verde: pasa.
Rojo: falla e indica qué variables derivaron.

    LOTE=datos/lote_mismo_origen.csv pytest tests/test_data_drift.py::test_lote_sin_data_drift   -> passed (verde)
    LOTE=datos/lote_derivado.csv     pytest tests/test_data_drift.py::test_lote_sin_data_drift   -> failed (rojo)

Las demás pruebas verifican el detector en sí: que marque verde y rojo donde corresponde (una
regresión que lo deje siempre en verde haría fallar la suite) y que no dependa del tipo con que se
leyó el CSV.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

from credito.drift import DISCRETAS, evaluar_lote, psi

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"


@pytest.fixture(scope="module")
def ref() -> pd.DataFrame:
    return pd.read_csv(DATOS / "referencia.csv")


def _detalle(r: dict) -> dict:
    return {d["variable"]: (d["prueba"], d["estadistico"]) for d in r["detalle"] if d["alerta"]}


def test_lote_sin_data_drift(ref):
    lote = Path(os.getenv("LOTE", DATOS / "lote_mismo_origen.csv"))
    r = evaluar_lote(ref, pd.read_csv(lote))
    assert r["estado"] == "verde", f"DATA DRIFT en {lote.name}: {_detalle(r)}"


@pytest.mark.parametrize("archivo, esperado, variables", [
    ("lote_mismo_origen.csv", "verde", set()),
    ("lote_derivado.csv", "rojo", {"ingreso_mensual", "monto_solicitado", "tipo_empleo"}),
])
def test_detector_distingue_mismo_origen_de_derivado(ref, archivo, esperado, variables):
    r = evaluar_lote(ref, pd.read_csv(DATOS / archivo))
    assert r["estado"] == esperado, _detalle(r)
    assert set(r["variables_con_drift"]) == variables


def test_tipos_del_csv_no_generan_falsas_alarmas(ref):
    lote = pd.read_csv(DATOS / "lote_mismo_origen.csv")
    lote["plazo_meses"] = lote["plazo_meses"].astype(float)  # "24.0" en lugar de "24"
    assert evaluar_lote(ref, lote)["estado"] == "verde"


def test_entero_no_exacto_se_rechaza(ref):
    lote = pd.read_csv(DATOS / "lote_mismo_origen.csv")
    lote["plazo_meses"] = lote["plazo_meses"].astype(float)
    lote.loc[0, "plazo_meses"] = 24.7
    with pytest.raises(ValueError, match="plazo_meses"):
        evaluar_lote(ref, lote)


def test_lote_sin_una_variable_falla_con_mensaje_claro(ref):
    lote = pd.read_csv(DATOS / "lote_mismo_origen.csv").drop(columns="deuda_actual")
    with pytest.raises(ValueError, match="deuda_actual"):
        evaluar_lote(ref, lote)


def test_psi_de_una_variable_consigo_misma_es_cero(ref):
    for v in DISCRETAS:
        assert psi(ref[v], ref[v]) == 0.0
