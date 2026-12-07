"""Pruebas del contrato de la API con un modelo entrenado en el momento (sin servidor de MLflow)."""
from fastapi.testclient import TestClient

from api import app as servicio
from credito.datos import OBJETIVO, VARIABLES, referencia
from credito.entrenar import construir

SOLICITUD = {"ingreso_mensual": 1800, "deuda_actual": 1500, "antiguedad_laboral": 4, "monto_solicitado": 6000,
             "plazo_meses": 24, "tipo_empleo": "asalariado", "proposito": "consumo"}


def cliente_con_modelo() -> TestClient:
    datos = referencia(n=1000)
    servicio.estado.update(modelo=construir("regresion_logistica", {"C": 1.0}).fit(datos[VARIABLES], datos[OBJETIVO]),
                           uri="models:/credito-riesgo@produccion", version=99, run_id="prueba")
    return TestClient(servicio.app)  # sin "with": no dispara la carga desde MLflow


def test_predict_devuelve_probabilidad_version_y_pod():
    r = cliente_con_modelo().post("/predict", json=SOLICITUD)
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["probabilidad_mora"] <= 1 and j["prediccion"] in (0, 1)
    assert j["modelo_version"] == 99 and j["pod"]


def test_entrada_invalida_422():
    assert cliente_con_modelo().post("/predict", json={**SOLICITUD, "ingreso_mensual": -1}).status_code == 422
    assert cliente_con_modelo().post("/predict", json={**SOLICITUD, "tipo_empleo": "otro"}).status_code == 422


def test_valores_extremos_422_y_no_500():
    c = cliente_con_modelo()
    extremo = {**SOLICITUD, "deuda_actual": 1e308, "monto_solicitado": 1e308, "ingreso_mensual": 0.0001}
    assert c.post("/predict", json=extremo).status_code == 422
    assert c.post("/predict", content='{"ingreso_mensual": Infinity}', headers={"Content-Type": "application/json"}).status_code == 422
    assert c.post("/predict", json={**SOLICITUD, "ingreso_mensual": 1_000_000, "monto_solicitado": 10_000_000}).status_code == 200


def test_health_503_sin_modelo():
    servicio.estado["modelo"] = None
    assert TestClient(servicio.app).get("/health").status_code == 503


def test_interfaz_html():
    r = cliente_con_modelo().get("/")
    assert r.status_code == 200 and "Evaluar solicitud" in r.text
