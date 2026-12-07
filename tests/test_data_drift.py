"""Prueba de data drift del lote de producción.

El lote se elige con la variable de entorno LOTE (por defecto, un lote del mismo origen que el
entrenamiento). Verde: pasa. Rojo: falla e indica qué variables derivaron.

    LOTE=datos/lote_mismo_origen.csv pytest tests/test_data_drift.py   -> passed (verde)
    LOTE=datos/lote_derivado.csv     pytest tests/test_data_drift.py   -> failed (rojo)
"""
import os
from pathlib import Path

import pandas as pd

from credito.drift import DISCRETAS, evaluar_lote, psi

RAIZ = Path(__file__).resolve().parents[1]


def test_lote_sin_data_drift():
    lote = Path(os.getenv("LOTE", RAIZ / "datos" / "lote_mismo_origen.csv"))
    ref = pd.read_csv(RAIZ / "datos" / "referencia.csv")
    r = evaluar_lote(ref, pd.read_csv(lote))
    detalle = {d["variable"]: (d["prueba"], d["estadistico"], f"{d['p_valor']:.2e}") for d in r["detalle"] if d["alerta"]}
    assert r["estado"] == "verde", f"DATA DRIFT en {lote.name}: {detalle}"


def test_psi_de_una_variable_consigo_misma_es_cero():
    ref = pd.read_csv(RAIZ / "datos" / "referencia.csv")
    for v in DISCRETAS:
        assert psi(ref[v], ref[v]) == 0.0
