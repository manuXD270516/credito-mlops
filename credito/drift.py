"""Detección de data drift: cada variable de un lote nuevo contra el baseline de entrenamiento.

Pruebas por tipo de variable:
- Continuas (ingreso, deuda, antigüedad, monto): Kolmogorov-Smirnov de dos muestras. No supone una
  distribución y compara la forma completa (no solo la media); las cuatro son asimétricas (gamma/exponencial).
- Discretas o categóricas (plazo_meses, tipo_empleo, proposito): PSI (índice de estabilidad poblacional),
  que decide la alerta; el p-valor de chi-cuadrado se informa solo como dato. KS no es válido con pocos valores
  repetidos (plazo tiene 7), y el PSI mide cuánto se movió cada categoría.

Umbrales:
- KS: alerta si p < 0,05/4 = 0,0125 (corrección de Bonferroni para mantener en 5 % la probabilidad de una
  falsa alarma entre las cuatro pruebas continuas).
- PSI: alerta si PSI > 0,10, el límite habitual en riesgo crediticio entre "estable" y "cambio moderado"
  (Siddiqi, 2006); 0,25 marca un cambio importante.
`calibrar()` verifica ambos umbrales con lotes simulados del mismo origen (tasa de falsas alarmas) y con
lotes derivados (tasa de detección), y mide la potencia del PSI ante cambios chicos del empleo informal.

Uso: python -m credito.drift --lote datos/lote_derivado.csv   (sale con código 1 si el estado es rojo)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from credito.datos import generar, referencia

CONTINUAS = ["ingreso_mensual", "deuda_actual", "antiguedad_laboral", "monto_solicitado"]
DISCRETAS = ["plazo_meses", "tipo_empleo", "proposito"]
ALFA_KS = 0.05 / len(CONTINUAS)
UMBRAL_PSI = 0.10
EPS = 1e-4
RAIZ = Path(__file__).resolve().parents[1]


def psi(ref: pd.Series, actual: pd.Series) -> float:
    categorias = sorted(set(ref.astype(str)) | set(actual.astype(str)))
    p = ref.astype(str).value_counts(normalize=True).reindex(categorias, fill_value=0).to_numpy() + EPS
    q = actual.astype(str).value_counts(normalize=True).reindex(categorias, fill_value=0).to_numpy() + EPS
    return float(np.sum((q - p) * np.log(q / p)))


def chi2(ref: pd.Series, actual: pd.Series) -> float:
    categorias = sorted(set(ref.astype(str)) | set(actual.astype(str)))
    tabla = np.vstack([ref.astype(str).value_counts().reindex(categorias, fill_value=0),
                       actual.astype(str).value_counts().reindex(categorias, fill_value=0)])
    return float(stats.chi2_contingency(tabla)[1])


def normalizar_lote(ref: pd.DataFrame, lote: pd.DataFrame) -> pd.DataFrame:
    """Valida el esquema del lote y lo lleva a los tipos de la referencia.

    Sin esto, un plazo_meses leído como float ("24.0") contaría como una categoría nueva frente a "24"
    y daría un PSI enorme sobre un lote sano. Falla con un mensaje claro si falta una variable o si un
    valor no se puede convertir.
    """
    faltan = [v for v in CONTINUAS + DISCRETAS if v not in lote.columns]
    if faltan:
        raise ValueError(f"al lote le faltan variables de entrada: {faltan}")
    lote = lote[CONTINUAS + DISCRETAS].copy()
    for v in CONTINUAS + DISCRETAS:
        try:
            if pd.api.types.is_integer_dtype(ref[v]):
                valores = pd.to_numeric(lote[v], errors="raise")
                if not (valores == valores.round()).all():
                    raise ValueError("hay valores no enteros")  # 24.7 no se redondea en silencio
                lote[v] = valores.astype(ref[v].dtype)
            elif pd.api.types.is_numeric_dtype(ref[v]):
                lote[v] = pd.to_numeric(lote[v], errors="raise").astype(float)
            else:
                lote[v] = lote[v].astype(str).str.strip()
        except (ValueError, TypeError) as e:
            raise ValueError(f"la variable {v} no tiene el tipo de la referencia ({ref[v].dtype}): {e}") from e
    return lote


def evaluar_lote(ref: pd.DataFrame, lote: pd.DataFrame) -> dict:
    """Compara cada variable del lote con la referencia.

    La alerta de las discretas la decide solo el PSI. El p-valor de chi-cuadrado se informa aparte
    (`chi2_p_informativo`), sin corrección por comparaciones múltiples, como referencia y no como regla.
    """
    lote = normalizar_lote(ref, lote)
    variables = []
    for v in CONTINUAS:
        r = stats.ks_2samp(ref[v], lote[v])
        variables.append({"variable": v, "tipo": "continua", "prueba": "Kolmogorov-Smirnov",
                          "estadistico": round(float(r.statistic), 4), "p_valor": float(r.pvalue),
                          "umbral": f"p < {ALFA_KS:.4f}", "alerta": bool(r.pvalue < ALFA_KS)})
    for v in DISCRETAS:
        valor = psi(ref[v], lote[v])
        variables.append({"variable": v, "tipo": "discreta/categórica", "prueba": "PSI",
                          "estadistico": round(valor, 4), "chi2_p_informativo": chi2(ref[v], lote[v]),
                          "umbral": f"PSI > {UMBRAL_PSI}", "alerta": bool(valor > UMBRAL_PSI)})
    alertas = [x["variable"] for x in variables if x["alerta"]]
    return {"estado": "rojo" if alertas else "verde", "variables_con_drift": alertas,
            "filas_referencia": len(ref), "filas_lote": len(lote), "detalle": variables}


def calibrar(n_lotes: int = 200, tam: int = 500) -> dict:
    """Tasa de falsas alarmas (lotes del mismo origen) y de detección (lotes derivados)."""
    ref = referencia()
    falsas = {v: 0 for v in CONTINUAS + DISCRETAS}
    rojos_mismo, rojos_derivado, psis = 0, 0, {v: [] for v in DISCRETAS}
    for i in range(n_lotes):
        r = evaluar_lote(ref, generar(tam, 10_000 + i))
        rojos_mismo += r["estado"] == "rojo"
        for d in r["detalle"]:
            falsas[d["variable"]] += d["alerta"]
            if d["variable"] in psis:
                psis[d["variable"]].append(d["estadistico"])
        rojos_derivado += evaluar_lote(ref, generar(tam, 20_000 + i, deriva_datos=True))["estado"] == "rojo"
    # Potencia ante un cambio chico: solo sube la proporción de empleo informal (base 12 %), el resto igual.
    potencia = {}
    for informal in (0.18, 0.24):
        alertas = 0
        for i in range(n_lotes):
            lote = generar(tam, 30_000 + i)
            resto = (1 - informal) / 0.88
            lote["tipo_empleo"] = np.random.default_rng(30_000 + i).choice(
                ["asalariado", "independiente", "informal"], tam, p=[0.60 * resto, 0.28 * resto, informal])
            r = evaluar_lote(ref, lote)
            alertas += next(d["alerta"] for d in r["detalle"] if d["variable"] == "tipo_empleo")
        potencia[f"informal_12_a_{round(informal * 100)}_pct"] = round(alertas / n_lotes, 4)
    return {
        "lotes": n_lotes, "tamano_lote": tam,
        "falsas_alarmas_por_variable": {v: round(c / n_lotes, 4) for v, c in falsas.items()},
        "lotes_mismo_origen_en_rojo": round(rojos_mismo / n_lotes, 4),
        "lotes_derivados_detectados": round(rojos_derivado / n_lotes, 4),
        "psi_percentil_99_mismo_origen": {v: round(float(np.percentile(x, 99)), 4) for v, x in psis.items()},
        "potencia_psi_tipo_empleo": potencia,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Prueba de data drift de un lote contra el baseline")
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument("--lote", help="CSV del lote nuevo")
    modo.add_argument("--calibrar", action="store_true", help="estima falsas alarmas y detección")
    args = ap.parse_args()
    if args.calibrar:
        print(json.dumps(calibrar(), indent=2, ensure_ascii=False))
        return 0
    ref = pd.read_csv(RAIZ / "datos" / "referencia.csv")
    r = evaluar_lote(ref, pd.read_csv(args.lote))
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 1 if r["estado"] == "rojo" else 0


if __name__ == "__main__":
    sys.exit(main())
