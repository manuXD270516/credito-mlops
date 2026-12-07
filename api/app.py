"""Servicio de inferencia del modelo de riesgo crediticio.

Carga el modelo desde el Model Registry de MLflow por su referencia (models:/<nombre>@<alias>),
no desde un archivo suelto, y expone la versión y el run que está sirviendo.
"""
from __future__ import annotations

import os
import socket
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

MODELO = os.getenv("MODELO_NOMBRE", "credito-riesgo")
ALIAS = os.getenv("MODELO_ALIAS", "produccion")
POD = os.getenv("HOSTNAME", socket.gethostname())
ESTATICOS = Path(__file__).parent / "static"

estado: dict = {"modelo": None}


class TipoEmpleo(str, Enum):
    asalariado = "asalariado"
    independiente = "independiente"
    informal = "informal"


class Proposito(str, Enum):
    consumo = "consumo"
    vehiculo = "vehiculo"
    vivienda = "vivienda"
    educacion = "educacion"


class Solicitud(BaseModel):
    ingreso_mensual: float = Field(gt=0, examples=[1800.0])
    deuda_actual: float = Field(ge=0, examples=[1500.0])
    antiguedad_laboral: float = Field(ge=0, le=60, examples=[4.0])
    monto_solicitado: float = Field(gt=0, examples=[6000.0])
    plazo_meses: int = Field(gt=0, le=120, examples=[24])
    tipo_empleo: TipoEmpleo = TipoEmpleo.asalariado
    proposito: Proposito = Proposito.consumo


def cargar_modelo(intentos: int = 30, espera: float = 2.0) -> None:
    """Resuelve el alias en el registro y carga esa versión (reintenta mientras MLflow arranca)."""
    uri = f"models:/{MODELO}@{ALIAS}"
    for intento in range(1, intentos + 1):
        try:
            version = MlflowClient().get_model_version_by_alias(MODELO, ALIAS)
            estado["modelo"] = mlflow.sklearn.load_model(uri)
            estado.update(uri=uri, version=int(version.version), run_id=version.run_id)
            print(f"[{POD}] modelo cargado: {uri} -> versión {version.version}, run {version.run_id}", flush=True)
            return
        except Exception as e:  # el servidor de MLflow puede no estar listo todavía
            print(f"[{POD}] intento {intento}/{intentos} sin modelo: {type(e).__name__}: {e}", flush=True)
            time.sleep(espera)
    raise RuntimeError(f"No se pudo cargar {uri}")


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI):
    cargar_modelo()
    yield


app = FastAPI(title="API de riesgo crediticio", version="1.0.0", lifespan=ciclo_de_vida)


@app.get("/health")
def health():
    if estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="modelo no cargado")
    return {"status": "ok", "pod": POD}


@app.get("/info")
def info():
    return {"modelo": MODELO, "alias": ALIAS, "uri": estado.get("uri"), "version": estado.get("version"),
            "run_id": estado.get("run_id"), "tracking_uri": mlflow.get_tracking_uri(), "pod": POD}


@app.post("/predict")
def predict(solicitud: Solicitud):
    if estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="modelo no cargado")
    x = pd.DataFrame([solicitud.model_dump(mode="json")])
    proba = float(estado["modelo"].predict_proba(x)[0, 1])
    return {
        "probabilidad_mora": round(proba, 4),
        "prediccion": int(proba >= 0.5),
        "decision": "rechazar" if proba >= 0.5 else "aprobar",
        "modelo_version": estado["version"],
        "run_id": estado["run_id"],
        "pod": POD,
    }


@app.get("/")
def interfaz():
    return FileResponse(ESTATICOS / "index.html")
