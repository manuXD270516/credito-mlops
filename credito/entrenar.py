"""Entrena varios modelos de riesgo crediticio, los registra en MLflow y versiona el elegido.

Uso (con el servidor de MLflow levantado, ver scripts/mlflow_local.sh):
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m credito.entrenar

Reproducibilidad: datos generados con semilla 42; partición estratificada 70/30 con random_state=42;
cada modelo con random_state=42 cuando el algoritmo lo admite.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credito.datos import OBJETIVO, VARIABLES, VARIABLES_CATEGORICAS, VARIABLES_NUMERICAS, referencia

SEMILLA = 42
EXPERIMENTO = "credito-riesgo"
MODELO_REGISTRADO = "credito-riesgo"
ALIAS_PRODUCCION = "produccion"
RAIZ = Path(__file__).resolve().parents[1]

# Configuraciones comparables: mismo preprocesamiento, mismos datos y misma partición.
CONFIGURACIONES = [
    ("regresion_logistica", {"C": 0.1}),
    ("regresion_logistica", {"C": 1.0}),
    ("regresion_logistica", {"C": 10.0}),
    ("random_forest", {"n_estimators": 200, "max_depth": 6}),
    ("random_forest", {"n_estimators": 300, "max_depth": 12}),
    ("gradient_boosting", {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 2}),
    ("gradient_boosting", {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3}),
    ("gradient_boosting", {"n_estimators": 400, "learning_rate": 0.1, "max_depth": 4}),
]


def construir(algoritmo: str, hp: dict) -> Pipeline:
    if algoritmo == "regresion_logistica":
        clf = LogisticRegression(max_iter=2000, random_state=SEMILLA, **hp)
    elif algoritmo == "random_forest":
        clf = RandomForestClassifier(random_state=SEMILLA, n_jobs=1, **hp)
    else:
        clf = GradientBoostingClassifier(random_state=SEMILLA, **hp)
    pre = ColumnTransformer([
        ("num", StandardScaler(), VARIABLES_NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), VARIABLES_CATEGORICAS),
    ])
    return Pipeline([("preprocesamiento", pre), ("clasificador", clf)])


def metricas(y, proba) -> dict[str, float]:
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "f1": f1_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
    }


def main() -> None:
    datos = referencia()
    (RAIZ / "datos").mkdir(exist_ok=True)
    datos.to_csv(RAIZ / "datos" / "referencia.csv", index=False)
    x, y = datos[VARIABLES], datos[OBJETIVO]
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=SEMILLA, stratify=y)

    mlflow.set_experiment(EXPERIMENTO)
    dataset = mlflow.data.from_pandas(datos, name="referencia-semilla-42", targets=OBJETIVO)
    resultados = []
    for algoritmo, hp in CONFIGURACIONES:
        nombre = algoritmo + "_" + "_".join(f"{k}={v}" for k, v in hp.items())
        with mlflow.start_run(run_name=nombre) as run:
            modelo = construir(algoritmo, hp).fit(x_tr, y_tr)
            proba = modelo.predict_proba(x_te)[:, 1]
            m = metricas(y_te, proba)
            mlflow.log_input(dataset, context="entrenamiento")
            mlflow.log_params({"algoritmo": algoritmo, **hp, "semilla": SEMILLA, "test_size": 0.3,
                               "estratificado": True, "filas": len(datos)})
            mlflow.log_metrics(m)
            mlflow.set_tags({"proyecto": "credito-mlops", "metrica_principal": "roc_auc"})
            mlflow.sklearn.log_model(
                modelo, name="modelo",
                signature=infer_signature(x_tr, modelo.predict(x_tr)),
                input_example=x_tr.head(3),
                # MLflow 3 serializa con skops; los árboles (RandomForest, GradientBoosting) se declaran
                # confiables porque el modelo lo genera este mismo script, no un tercero.
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
            resultados.append({"run_id": run.info.run_id, "nombre": nombre, "algoritmo": algoritmo, **m})
            print(f"{nombre:<60} roc_auc={m['roc_auc']:.4f} f1={m['f1']:.4f}")

    # Versión 1: mejor modelo lineal (línea base interpretable). Versión 2: mejor modelo por ROC AUC.
    lineal = max((r for r in resultados if r["algoritmo"] == "regresion_logistica"), key=lambda r: r["roc_auc"])
    mejor = max(resultados, key=lambda r: r["roc_auc"])
    client = MlflowClient()
    registro = {}
    for etiqueta, r in (("baseline", lineal), (ALIAS_PRODUCCION, mejor)):
        mv = mlflow.register_model(f"runs:/{r['run_id']}/modelo", MODELO_REGISTRADO)
        client.set_registered_model_alias(MODELO_REGISTRADO, etiqueta, mv.version)
        client.update_model_version(MODELO_REGISTRADO, mv.version,
                                    description=f"{r['nombre']} · roc_auc={r['roc_auc']:.4f} · alias {etiqueta}")
        registro[etiqueta] = {"version": int(mv.version), "run_id": r["run_id"], "run": r["nombre"],
                              "roc_auc": round(r["roc_auc"], 4), "f1": round(r["f1"], 4)}
    (RAIZ / "registro.json").write_text(json.dumps(registro, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(registro, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    main()
