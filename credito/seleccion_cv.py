"""Control de la selección del modelo: validación cruzada sobre el train, sin tocar el test.

`credito.entrenar` elige la versión de producción por ROC AUC sobre el test del 30 %, que es también el
conjunto con el que se informa la métrica, así que esa cifra es algo optimista. Este script repite la
comparación con validación cruzada estratificada de 5 particiones sobre el 70 % de entrenamiento (la
misma partición, semilla 42) y registra media y desvío de cada configuración en el experimento
`credito-seleccion-cv`. Si el modelo desplegado también gana o empata en la validación cruzada, la
elección no depende del test.

Uso: MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m credito.seleccion_cv
"""
from __future__ import annotations

import json
import os

import mlflow
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from credito.datos import OBJETIVO, VARIABLES, referencia
from credito.entrenar import CONFIGURACIONES, SEMILLA, construir


def main() -> None:
    datos = referencia()
    x_tr, _, y_tr, _ = train_test_split(datos[VARIABLES], datos[OBJETIVO], test_size=0.3,
                                        random_state=SEMILLA, stratify=datos[OBJETIVO])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    mlflow.set_experiment("credito-seleccion-cv")
    filas = []
    for algoritmo, hp in CONFIGURACIONES:
        nombre = algoritmo + "_" + "_".join(f"{k}={v}" for k, v in hp.items())
        aucs = cross_val_score(construir(algoritmo, hp), x_tr, y_tr, cv=cv, scoring="roc_auc")
        fila = {"configuracion": nombre, "cv_auc_media": round(float(aucs.mean()), 4),
                "cv_auc_desvio": round(float(aucs.std(ddof=1)), 4)}
        filas.append(fila)
        with mlflow.start_run(run_name=nombre):
            mlflow.log_params({"algoritmo": algoritmo, **hp, "cv_particiones": 5, "semilla": SEMILLA})
            mlflow.log_metrics({"cv_auc_media": fila["cv_auc_media"], "cv_auc_desvio": fila["cv_auc_desvio"]})
    filas.sort(key=lambda f: -f["cv_auc_media"])
    mejor = filas[0]
    # Regla de un error estándar: entre las que quedan a menos de 1 EE de la mejor, la más simple sirve igual.
    ee = mejor["cv_auc_desvio"] / np.sqrt(5)
    empatadas = [f["configuracion"] for f in filas if mejor["cv_auc_media"] - f["cv_auc_media"] <= ee]
    print(json.dumps({"ranking_cv": filas, "mejor_cv": mejor["configuracion"],
                      "error_estandar_mejor": round(float(ee), 4), "dentro_de_1_ee": empatadas},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    main()
