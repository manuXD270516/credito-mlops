"""Generador sintético de solicitudes de crédito (con semilla) y escenarios de deriva.

Se usa un generador en lugar de un dataset público porque la regla que produce la etiqueta es
explícita: eso permite inyectar data drift (cambian las distribuciones de entrada) y concept drift
(cambia la regla entrada -> salida) de forma controlada y reproducible, como sugiere la consigna.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VARIABLES_NUMERICAS = ["ingreso_mensual", "deuda_actual", "antiguedad_laboral", "monto_solicitado", "plazo_meses"]
VARIABLES_CATEGORICAS = ["tipo_empleo", "proposito"]
VARIABLES = VARIABLES_NUMERICAS + VARIABLES_CATEGORICAS
OBJETIVO = "moroso"

PLAZOS = [6, 12, 18, 24, 36, 48, 60]
TIPOS_EMPLEO = ["asalariado", "independiente", "informal"]
PROPOSITOS = ["consumo", "vehiculo", "vivienda", "educacion"]
RIESGO_EMPLEO = {"asalariado": 0.0, "independiente": 0.15, "informal": 0.35}
UMBRAL = 0.55


def _entradas(rng: np.random.Generator, n: int, deriva_datos: bool) -> pd.DataFrame:
    ingreso = rng.gamma(4.0, 400.0, n) + 300
    deuda = rng.gamma(2.0, 900.0, n)
    antiguedad = rng.exponential(5.0, n).clip(0, 35)
    monto = rng.gamma(2.5, 2200.0, n) + 500
    plazo = rng.choice(PLAZOS, n)
    p_empleo = [0.60, 0.28, 0.12]
    if deriva_datos:
        # Escenario de recesión: caen los ingresos, se piden montos mayores y crece el empleo informal.
        ingreso = ingreso * 0.75
        monto = monto * 1.30
        p_empleo = [0.40, 0.30, 0.30]
    empleo = rng.choice(TIPOS_EMPLEO, n, p=p_empleo)
    proposito = rng.choice(PROPOSITOS, n, p=[0.45, 0.25, 0.20, 0.10])
    return pd.DataFrame({
        "ingreso_mensual": ingreso.round(2),
        "deuda_actual": deuda.round(2),
        "antiguedad_laboral": antiguedad.round(2),
        "monto_solicitado": monto.round(2),
        "plazo_meses": plazo.astype(int),
        "tipo_empleo": empleo,
        "proposito": proposito,
    })


def _score_original(x: pd.DataFrame) -> np.ndarray:
    cuota = x["monto_solicitado"] / x["plazo_meses"]
    carga = (x["deuda_actual"] * 0.04 + cuota) / x["ingreso_mensual"]
    return (2.2 * carga - 0.06 * x["antiguedad_laboral"] + x["tipo_empleo"].map(RIESGO_EMPLEO)).to_numpy()


def _score_nuevo(x: pd.DataFrame) -> np.ndarray:
    """Regla posterior al cambio de concepto: tras una reforma de cobranza, la carga financiera pesa
    menos, la antigüedad deja de proteger y el riesgo pasa a depender del plazo y del propósito."""
    cuota = x["monto_solicitado"] / x["plazo_meses"]
    carga = (x["deuda_actual"] * 0.04 + cuota) / x["ingreso_mensual"]
    proposito = x["proposito"].map({"consumo": 0.30, "vehiculo": 0.0, "vivienda": -0.10, "educacion": 0.20})
    # -0.45 mantiene la prevalencia de mora cerca de la original (~32 %): cambia la relación, no la tasa.
    return (0.8 * carga + 0.012 * x["plazo_meses"] + 0.02 * x["antiguedad_laboral"] + proposito - 0.45).to_numpy()


def generar(n: int, semilla: int, deriva_datos: bool = False, cambio_concepto: float = 0.0) -> pd.DataFrame:
    """Genera n solicitudes con etiqueta.

    deriva_datos: cambia las distribuciones de entrada (data drift).
    cambio_concepto: 0 = regla original, 1 = regla nueva; valores intermedios mezclan ambas (concept drift).
    """
    rng = np.random.default_rng(semilla)
    x = _entradas(rng, n, deriva_datos)
    w = float(np.clip(cambio_concepto, 0.0, 1.0))
    score = (1 - w) * _score_original(x) + w * _score_nuevo(x) + rng.normal(0, 0.35, n)
    x[OBJETIVO] = (score > UMBRAL).astype(int)
    return x


def referencia(n: int = 5000, semilla: int = 42) -> pd.DataFrame:
    """Conjunto de referencia (entrenamiento y baseline de drift)."""
    return generar(n, semilla)
