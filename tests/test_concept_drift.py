"""Pruebas del criterio de reentrenamiento por concept drift.

El criterio (AUC < umbral durante 3 lotes consecutivos) se prueba con series sintéticas. La prueba de
punta a punta usa un modelo entrenado en el momento con la regla original y lotes donde la regla
cambia: tiene que pasar sin alarma con la regla original y dispararla tras el cambio. No necesita MLflow.
"""
import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from credito.concepto import LOTES, SOSTENIDO, TAM, cambio, lote_alarma
from credito.datos import OBJETIVO, VARIABLES, VARIABLES_CATEGORICAS, generar, referencia


@pytest.mark.parametrize("aucs, esperado", [
    ([0.90, 0.89, 0.91, 0.90], None),                 # sano
    ([0.90, 0.80, 0.90, 0.80, 0.90], None),           # bajones aislados: no alcanza
    ([0.90, 0.80, 0.79, 0.90, 0.80], None),           # dos seguidos y se recupera
    ([0.90, 0.80, 0.79, 0.78, 0.70], 4),              # tres seguidos: alarma en el tercero
])
def test_criterio_tres_lotes_consecutivos(aucs, esperado):
    assert SOSTENIDO == 3
    assert lote_alarma(aucs, umbral=0.84) == esperado


def test_cambio_de_regla_por_lote():
    assert cambio(1) == cambio(8) == 0.0
    assert 0 < cambio(9) < cambio(14) < 1
    assert cambio(15) == cambio(LOTES) == 1.0


@pytest.fixture(scope="module")
def modelo():
    ref = referencia()
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), VARIABLES_CATEGORICAS)],
                             remainder="passthrough")
    m = Pipeline([("prep", prep), ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=42))])
    return m.fit(ref[VARIABLES], ref[OBJETIVO])


def _aucs(modelo, semilla, concepto):
    out = []
    for k in range(1, LOTES + 1):
        l = generar(TAM, semilla + k, cambio_concepto=concepto(k))
        out.append(roc_auc_score(l[OBJETIVO], modelo.predict_proba(l[VARIABLES])[:, 1]))
    return out


def test_detecta_concept_drift_y_no_alarma_sin_cambio(modelo):
    # El umbral se calibra con una serie sana y se evalúa en series distintas (semillas disjuntas):
    # si se verificara sobre la misma serie que lo define, el "verde" no podría fallar.
    calibracion = _aucs(modelo, 30_000, lambda k: 0.0)
    umbral = float(np.mean(calibracion) - 3 * np.std(calibracion, ddof=1))
    sana = _aucs(modelo, 35_000, lambda k: 0.0)
    assert lote_alarma(sana, umbral) is None                        # verde: misma regla, serie independiente
    alarma = lote_alarma(_aucs(modelo, 40_000, cambio), umbral)     # rojo: la regla cambia desde el lote 9
    assert alarma is not None and 9 <= alarma <= 16
