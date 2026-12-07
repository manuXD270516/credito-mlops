"""Simulación de concept drift y criterio de reentrenamiento.

El modelo en producción (models:/credito-riesgo@produccion) puntúa 24 lotes semanales de 500
solicitudes. Las entradas salen siempre de la misma distribución; lo que cambia es la regla que genera
la mora: lotes 1-8 regla original, 9-14 transición gradual, 15-24 regla nueva.

Criterio de reentrenamiento: alarma cuando el ROC AUC del lote cae por debajo de
media_base - 3 * desvío_base durante 3 lotes consecutivos. La media y el desvío salen de 50 lotes del
mismo origen (sin cambio de concepto): con ese umbral un lote normal cae debajo con probabilidad cercana
al 0,1 %, y exigir 3 seguidos evita reaccionar a un lote ruidoso.

Uso: MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m credito.concepto
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from credito.datos import OBJETIVO, VARIABLES, generar
from credito.drift import CONTINUAS, evaluar_lote, psi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
LOTES, TAM, SOSTENIDO = 24, 500, 3


def cambio(lote: int) -> float:
    if lote <= 8:
        return 0.0
    if lote >= 15:
        return 1.0
    return (lote - 8) / 7


def main() -> None:
    modelo = mlflow.sklearn.load_model("models:/credito-riesgo@produccion")
    ref = generar(5000, 42)
    score_ref = modelo.predict_proba(ref[VARIABLES])[:, 1]

    base = [roc_auc_score(l[OBJETIVO], modelo.predict_proba(l[VARIABLES])[:, 1])
            for l in (generar(TAM, 30_000 + i) for i in range(50))]
    media, desvio = float(np.mean(base)), float(np.std(base, ddof=1))
    umbral = media - 3 * desvio

    filas, seguidos, alarma = [], 0, None
    for k in range(1, LOTES + 1):
        lote = generar(TAM, 40_000 + k, cambio_concepto=cambio(k))
        proba = modelo.predict_proba(lote[VARIABLES])[:, 1]
        auc = roc_auc_score(lote[OBJETIVO], proba)
        f1 = f1_score(lote[OBJETIVO], (proba >= 0.5).astype(int))
        # Señales disponibles SIN etiqueta: drift de entradas y de la distribución del score.
        datos = evaluar_lote(ref, lote)
        bordes = np.linspace(0, 1, 11)
        psi_score = psi(pd.Series(np.digitize(score_ref, bordes)), pd.Series(np.digitize(proba, bordes)))
        seguidos = seguidos + 1 if auc < umbral else 0
        if seguidos >= SOSTENIDO and alarma is None:
            alarma = k
        filas.append({"lote": k, "cambio_concepto": round(cambio(k), 3), "roc_auc": round(auc, 4), "f1": round(f1, 4),
                      "tasa_mora_real": round(float(lote[OBJETIVO].mean()), 4),
                      "tasa_mora_predicha": round(float((proba >= 0.5).mean()), 4),
                      "data_drift": datos["estado"], "psi_score": round(psi_score, 4),
                      "bajo_umbral": auc < umbral, "alarma": alarma == k})

    resumen = {"auc_base_media": round(media, 4), "auc_base_desvio": round(desvio, 4), "umbral_auc": round(umbral, 4),
               "lotes_consecutivos": SOSTENIDO, "primer_lote_bajo_umbral": next((f["lote"] for f in filas if f["bajo_umbral"]), None),
               "lote_alarma_reentrenamiento": alarma, "lotes": filas}
    salida = RAIZ / "evidencias"
    (salida / "05-concept-drift.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    x = [f["lote"] for f in filas]
    ax[0].plot(x, [f["roc_auc"] for f in filas], "o-", label="ROC AUC del lote (con etiquetas)")
    ax[0].plot(x, [f["f1"] for f in filas], "s--", alpha=.7, label="F1 del lote")
    ax[0].axhline(umbral, color="crimson", ls=":", label=f"umbral AUC = media − 3σ = {umbral:.3f}")
    ax[0].axvspan(8.5, 14.5, color="orange", alpha=.12, label="transición de la regla")
    ax[0].axvspan(14.5, LOTES + .5, color="red", alpha=.08, label="regla nueva")
    if alarma:
        ax[0].axvline(alarma, color="crimson", lw=2, label=f"alarma de reentrenamiento (lote {alarma})")
    ax[0].set_ylabel("métrica"); ax[0].set_title("Concept drift: degradación del modelo en producción por lote")
    ax[0].legend(fontsize=8, loc="lower left"); ax[0].grid(alpha=.3)
    ax[1].plot(x, [f["psi_score"] for f in filas], "o-", color="gray", label="PSI del score (sin etiquetas)")
    ax[1].plot(x, [f["tasa_mora_real"] for f in filas], "^-", color="green", label="tasa de mora real")
    ax[1].axhline(0.10, color="gray", ls=":", label="PSI 0,10")
    ax[1].set_xlabel("lote semanal"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(salida / "05-concept-drift.png", dpi=130)

    mlflow.set_experiment("credito-monitoreo")
    with mlflow.start_run(run_name="concept-drift-24-lotes"):
        mlflow.log_params({"lotes": LOTES, "tam_lote": TAM, "sostenido": SOSTENIDO, "umbral_auc": round(umbral, 4)})
        for f in filas:
            mlflow.log_metrics({"roc_auc_lote": f["roc_auc"], "f1_lote": f["f1"], "psi_score": f["psi_score"]}, step=f["lote"])
        mlflow.log_artifact(str(salida / "05-concept-drift.png"))
    print(json.dumps({k: v for k, v in resumen.items() if k != "lotes"}, indent=2, ensure_ascii=False))
    for f in filas:
        print(f)


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    main()
