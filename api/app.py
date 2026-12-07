"""Servicio de inferencia del modelo de riesgo crediticio.

Carga el modelo desde el Model Registry de MLflow por su referencia (models:/<nombre>@<alias>),
no desde un archivo suelto, y expone la versión y el run que está sirviendo.
"""
from __future__ import annotations

import math
import os
import socket
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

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


# Plazos que existen en los datos de entrenamiento (credito.datos.PLAZOS; lo comprueba una prueba).
PlazoMeses = Literal[6, 12, 18, 24, 36, 48, 60]


class Solicitud(BaseModel):
    # Cotas realistas, sin infinitos ni NaN, todos los campos obligatorios y ninguno desconocido:
    # un campo mal escrito ("tipo_emplo") devuelve 422 en lugar de caer en silencio a un valor por defecto.
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    ingreso_mensual: float = Field(ge=50, le=1_000_000, examples=[1800.0])
    deuda_actual: float = Field(ge=0, le=10_000_000, examples=[1500.0])
    antiguedad_laboral: float = Field(ge=0, le=60, examples=[4.0])
    monto_solicitado: float = Field(gt=0, le=10_000_000, examples=[6000.0])
    plazo_meses: PlazoMeses = Field(examples=[24])
    tipo_empleo: TipoEmpleo
    proposito: Proposito


def cargar_modelo(intentos: int = 30, espera: float = 2.0) -> None:
    """Resuelve el alias en el registro y carga exactamente esa versión (reintenta mientras MLflow arranca).

    El alias se resuelve una sola vez y el modelo se carga por número de versión, así lo que informa
    /info es siempre lo que está cargado aunque el alias se mueva durante el arranque. Si MLflow no
    responde en intentos * espera segundos el proceso termina con error y Kubernetes reinicia el pod
    (CrashLoopBackOff con espera creciente) hasta que el registro vuelva.
    """
    uri = f"models:/{MODELO}@{ALIAS}"
    for intento in range(1, intentos + 1):
        try:
            version = MlflowClient().get_model_version_by_alias(MODELO, ALIAS)
            uri_version = f"models:/{MODELO}/{version.version}"
            estado["modelo"] = mlflow.sklearn.load_model(uri_version)
            estado.update(uri=uri, uri_cargada=uri_version, version=int(version.version), run_id=version.run_id)
            print(f"[{POD}] modelo cargado: {uri} -> {uri_version}, run {version.run_id}", flush=True)
            return
        except Exception as e:  # el servidor de MLflow puede no estar listo todavía
            print(f"[{POD}] intento {intento}/{intentos} sin modelo: {type(e).__name__}: {e}", flush=True)
            time.sleep(espera)
    raise RuntimeError(f"No se pudo cargar {uri}")


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI):
    cargar_modelo()
    yield


app = FastAPI(title="API de riesgo crediticio", version="1.2.0", lifespan=ciclo_de_vida)


@app.exception_handler(RequestValidationError)
async def entrada_invalida(_: Request, exc: RequestValidationError):
    # 422 sin repetir el valor recibido: un Infinity o NaN no se puede serializar en JSON estricto.
    errores = [{"campo": ".".join(str(x) for x in e.get("loc", ())), "error": e.get("msg")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errores})


@app.get("/health")
def health():
    if estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="modelo no cargado")
    return {"status": "ok", "pod": POD}


@app.get("/info")
def info():
    return {"modelo": MODELO, "alias": ALIAS, "uri": estado.get("uri"), "uri_cargada": estado.get("uri_cargada"),
            "version": estado.get("version"),
            "run_id": estado.get("run_id"), "tracking_uri": mlflow.get_tracking_uri(), "pod": POD}


@app.post("/predict")
def predict(solicitud: Solicitud):
    if estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="modelo no cargado")
    x = pd.DataFrame([solicitud.model_dump(mode="json")])
    proba = float(estado["modelo"].predict_proba(x)[0, 1])
    if not math.isfinite(proba):
        raise HTTPException(status_code=422, detail="la solicitud produce una probabilidad no finita")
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
