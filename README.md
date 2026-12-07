# credito-mlops

Proyecto final de **ML-Ops y Puesta en Producción** (MIAV1E514). Lleva un modelo de riesgo crediticio desde el entrenamiento hasta un despliegue reproducible y observable:

- **MLflow**: seguimiento de experimentos, Model Registry y alias de despliegue.
- **Docker**: dos imágenes propias, la API de inferencia y el servidor de MLflow.
- **Kubernetes**: tres réplicas detrás de un Service LoadBalancer.
- **Drift**: pruebas automatizadas de data drift y concept drift.

Una UI en HTML y JavaScript consume la API desplegada en el clúster (puntos extra).

| Pieza | Qué hay | Dónde |
|---|---|---|
| Datos | Generador sintético de solicitudes de crédito (7 variables de entrada, objetivo `moroso`), semilla 42 | [`credito/datos.py`](credito/datos.py) |
| Fase 1 | 8 runs (3 regresiones logísticas, 2 random forest, 3 gradient boosting) en el experimento `credito-riesgo`; modelo `credito-riesgo` con 2 versiones y alias `baseline` y `produccion` | [`credito/entrenar.py`](credito/entrenar.py), [`registro.json`](registro.json) |
| Fase 2 | `api.Dockerfile` (FastAPI) y `mlflow.Dockerfile`, base fijada por digest, dependencias fijadas en `requirements.txt` | [`docker/`](docker/), [`api/`](api/) |
| Fase 3 | Namespace, MLflow (1 réplica) y API (3 réplicas, sondas, RollingUpdate) | [`k8s/`](k8s/) |
| Fase 4 | KS y PSI con umbrales calibrados; simulación de concept drift con criterio de reentrenamiento | [`credito/drift.py`](credito/drift.py), [`credito/concepto.py`](credito/concepto.py), [`tests/`](tests/) |
| Extra | UI servida por la propia API en `/` | [`api/static/index.html`](api/static/index.html) |
| Documentación | Arquitectura y decisiones, reparto de trabajo, guion de la defensa | [`docs/`](docs/) |
| Evidencia | Registros de terminal y capturas de cada fase | [`evidencias/`](evidencias/) |

## Modelo desplegado

El servicio carga `models:/credito-riesgo@produccion`, nunca una ruta de archivo:

| Alias | Versión | Run | Configuración | ROC AUC (test) | F1 |
|---|---|---|---|---|---|
| `produccion` | **2** | `784a681b3e4947049aa038fae7a8f86a` | gradient boosting, 150 árboles, learning_rate 0,1, profundidad 2 | 0,9025 | 0,7371 |
| `baseline` | 1 | `8b721a03a90c463eb10b1aebce5a5f03` | regresión logística, C = 0,1 | 0,8774 | 0,7022 |

`GET /info` devuelve la versión, el run y el pod que respondió, así que la trazabilidad se puede comprobar en vivo contra el clúster.

## Requisitos

- Docker Desktop con Kubernetes activado. Se probó con Docker 29.10.1, Kubernetes v1.37.0 y el nodo `desktop-control-plane`.
- Python 3.12 y [uv](https://docs.astral.sh/uv/), solo para entrenar y correr las pruebas fuera de los contenedores.
- Una terminal bash. En Windows sirve Git Bash.

## Reproducción de punta a punta

Todos los comandos se ejecutan desde la raíz del repositorio.

### 1. Entorno local

```bash
git clone https://github.com/manuXD270516/credito-mlops.git
cd credito-mlops
uv venv --python 3.12 .venv
source .venv/Scripts/activate      # en Linux o macOS: source .venv/bin/activate
uv pip install -r requirements-dev.txt
```

### 2. Fase 1: entrenamiento con MLflow

En una terminal, levantá el servidor de MLflow. Usa SQLite y sirve los artefactos por proxy en `mlflow-store/`:

```bash
bash scripts/mlflow_local.sh
```

En otra terminal, con el entorno activado:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m credito.entrenar
```

La interfaz queda en <http://127.0.0.1:5000>. Para la demostración en vivo (ordenar por `roc_auc`, comparar runs, abrir el Model Registry) seguí el guion de [`docs/DEFENSA.md`](docs/DEFENSA.md).

### 3. Fase 2: imágenes y prueba del contenedor

```bash
bash scripts/construir_imagenes.sh
bash scripts/probar_contenedor.sh
```

La imagen de MLflow incluye el almacén `mlflow-store/` generado en el paso 2. Por eso el clúster sirve exactamente los runs y versiones que se ven en la interfaz local.

### 4. Fase 3: despliegue en Kubernetes y las cuatro demostraciones

```bash
bash scripts/desplegar_k8s.sh
bash scripts/demostraciones_k8s.sh
```

`desplegar_k8s.sh` carga las imágenes en el nodo del clúster con `ctr images import`. Docker Desktop usa un clúster kind y no ve las imágenes locales de Docker. La API queda en <http://localhost:8095>, y la UI en la misma dirección.

### 5. Fase 4: data drift y concept drift

```bash
python -m pytest -q tests/test_api.py
bash scripts/data_drift.sh
python -m credito.concepto
```

- `data_drift.sh` genera un lote del mismo origen, que sale verde, y uno con deriva de recesión, que sale rojo, y corre la prueba sobre cada uno.
- `credito.concepto` usa el modelo `@produccion` sobre 24 lotes con cambio de regla, guarda la gráfica en `evidencias/05-concept-drift.png` y registra el run en el experimento `credito-monitoreo`.

### Limpieza

```bash
kubectl delete namespace credito-mlops
powershell -File scripts/detener_mlflow_local.ps1   # en Linux: detener el proceso de mlflow server
```

## Evidencias

| Archivo | Contenido |
|---|---|
| `evidencias/01-entrenamiento-mlflow.txt` | Salida del entrenamiento: 8 runs, versiones y alias |
| `evidencias/capturas/01-mlflow-runs.png` | Experimento ordenado por `roc_auc` |
| `evidencias/capturas/01b-mlflow-comparacion.png` | Vista de comparación de los 8 runs |
| `evidencias/capturas/01c-mlflow-run-produccion.png` | Run del modelo desplegado, enlazado a `credito-riesgo v2` |
| `evidencias/capturas/02-mlflow-registro.png` | Model Registry con alias `produccion` (v2) y `baseline` (v1) |
| `evidencias/02-docker-contenedor.txt` | Imágenes, versiones, predicciones y validación de entrada (422) dentro de contenedores |
| `evidencias/03-k8s-despliegue.txt` | Despliegue: 3/3 réplicas de la API y 1/1 de MLflow |
| `evidencias/03-k8s-demostraciones.txt` | Réplicas, balanceo, autorreparación (0 fallos en 123 peticiones) y escalado 3 → 5 → 3 |
| `evidencias/capturas/03-ui-prediccion.png` | UI contra el clúster, con el pod que respondió |
| `evidencias/04-data-drift.txt` | Prueba verde y roja, detalle por variable y calibración de umbrales |
| `evidencias/05-concept-drift.{txt,json,png}` | Métricas por lote, alarma de reentrenamiento y gráfica temporal |

## Documentación

- [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md): arquitectura, decisiones, trazabilidad del modelo desplegado, diseño del drift y retraso de etiquetas.
- [`docs/REPARTO.md`](docs/REPARTO.md): reparto de trabajo (proyecto individual).
- [`docs/DEFENSA.md`](docs/DEFENSA.md): guion de la demostración en vivo.
