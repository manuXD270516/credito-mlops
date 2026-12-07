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
| Fase 1 | 8 runs (3 regresiones logísticas, 2 random forest, 3 gradient boosting) en el experimento `credito-riesgo`; modelo `credito-riesgo` con 2 versiones y alias `baseline` y `produccion`; control de la selección con validación cruzada | [`credito/entrenar.py`](credito/entrenar.py), [`credito/seleccion_cv.py`](credito/seleccion_cv.py), [`registro.json`](registro.json) |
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
python -m pytest -q                # 20 pruebas: API, data drift y concept drift (no necesitan MLflow)
```

### 2. Fase 1: entrenamiento con MLflow

Hay dos caminos. Uno da exactamente los identificadores documentados; el otro reentrena desde cero.

**a) El almacén de la corrida entregada**, con los mismos run_id, versiones y alias que figuran en este README y en `docs/`. Se descarga del release `almacen-v1.1.0` del repositorio y se verifica su SHA-256:

```bash
bash scripts/descargar_almacen.sh
```

**b) Reentrenar desde cero.** Partí de un `mlflow-store/` vacío o inexistente. Si ya hay uno, el script crea las versiones 3 y 4 y mueve los alias. Los `run_id` van a ser otros, pero las métricas coinciden al cuarto decimal porque todo usa semilla 42 (por ejemplo, 0,9025 y 0,7371 para la versión 2).

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m credito.entrenar          # con el servidor levantado, ver abajo
python -m credito.seleccion_cv      # control de la selección con validación cruzada sobre el train
```

En los dos casos el servidor se levanta en otra terminal con `bash scripts/mlflow_local.sh` (SQLite y artefactos por proxy en `mlflow-store/`). La interfaz queda en <http://127.0.0.1:5000>. Para la demostración en vivo (ordenar por `roc_auc`, comparar runs, abrir el Model Registry) seguí el guion de [`docs/DEFENSA.md`](docs/DEFENSA.md).

### 3. Fase 4, primera parte: concept drift

Necesita el servidor de MLflow levantado, porque usa el modelo `@produccion` y registra el run en `credito-monitoreo`. Sobrescribe `evidencias/05-*` y sale con código 1 cuando se dispara la alarma de reentrenamiento, que es lo esperado en esta simulación.

```bash
python -m credito.concepto
```

Conviene correrlo antes del paso 4, para que la imagen de MLflow incluya también el experimento `credito-monitoreo`.

### 4. Fase 2: imágenes y prueba del contenedor

```bash
bash scripts/construir_imagenes.sh   # credito-api:1.2.0 y credito-mlflow:1.2.0
bash scripts/probar_contenedor.sh
```

La imagen de MLflow copia el almacén `mlflow-store/` en el momento del build: es una **instantánea**. Lo que cambie después en el MLflow local no llega al clúster hasta reconstruir la imagen y volver a desplegar.

### 5. Fase 3: despliegue en Kubernetes y las cuatro demostraciones

```bash
bash scripts/desplegar_k8s.sh
bash scripts/demostraciones_k8s.sh
bash scripts/rollback_demo.sh        # opcional: produccion -> v1 y de vuelta a v2 en el clúster
bash scripts/caida_mlflow.sh        # opcional: MLflow cae, el servicio sigue y se recupera (unos 3 min)
```

`desplegar_k8s.sh` está pensado para el Kubernetes de Docker Desktop. Ese clúster es kind y no ve las imágenes locales, así que el script las carga en el nodo con `ctr images import`. La API y la UI quedan en <http://localhost:8095>. En otro clúster local cambia la carga de imágenes y, si no hay LoadBalancer, el acceso:

| Clúster | Cargar las imágenes | Acceso a la API |
|---|---|---|
| kind | `kind load docker-image credito-api:1.2.0 credito-mlflow:1.2.0` | `kubectl -n credito-mlops port-forward svc/credito-api 8095:8095` |
| minikube | `minikube image load credito-api:1.2.0` (y la de MLflow) | `minikube service -n credito-mlops credito-api` o port-forward |
| k3d | `k3d image import credito-api:1.2.0 credito-mlflow:1.2.0` | port-forward |

Después de cargar las imágenes: `kubectl apply -f k8s/`.

### 6. Fase 4, segunda parte: data drift

```bash
bash scripts/data_drift.sh
```

Genera un lote del mismo origen y otro con deriva de recesión, y corre la prueba sobre cada uno: el primero sale verde y el segundo rojo. Al final, la calibración de umbrales simula 200 lotes de cada tipo.

### Limpieza

```bash
kubectl delete namespace credito-mlops
powershell -File scripts/detener_mlflow_local.ps1   # en Linux: detener el proceso de mlflow server
```

## Evidencias

| Archivo | Contenido |
|---|---|
| `evidencias/01-entrenamiento-mlflow.txt` | Salida del entrenamiento: 8 runs, versiones y alias |
| `evidencias/capturas/01-mlflow-runs.png` | Experimento filtrado por `metrics.roc_auc > 0.89` y ordenado por `roc_auc`, con las métricas visibles |
| `evidencias/capturas/01b-mlflow-comparacion.png` | Vista de comparación de los 8 runs |
| `evidencias/capturas/01c-mlflow-run-produccion.png` | Run del modelo desplegado, enlazado a `credito-riesgo v2` |
| `evidencias/capturas/02-mlflow-registro.png` | Model Registry con alias `produccion` (v2) y `baseline` (v1) |
| `evidencias/02-docker-contenedor.txt` | Imágenes 1.2.0, versiones, predicciones y validación de entrada (422) dentro de contenedores |
| `evidencias/03-k8s-despliegue.txt` | Rolling update a 1.2.0: 3/3 réplicas de la API y 1/1 de MLflow; un campo mal escrito devuelve 422 |
| `evidencias/03-k8s-demostraciones.txt` | Réplicas, balanceo, autorreparación (0 fallos en 143 consultas a `/health` y en 143 inferencias) y escalado 3 → 5 → 3 |
| `evidencias/capturas/03-ui-prediccion.png` | UI contra el clúster, con el pod que respondió |
| `evidencias/04-data-drift.txt` | Prueba verde y roja, detalle por variable y calibración de umbrales |
| `evidencias/05-concept-drift.{txt,json,png}` | Métricas por lote, alarma de reentrenamiento, gráfica temporal y falsas alarmas en 100 series sanas |
| `evidencias/06-seleccion-cv.txt` | Validación cruzada de las 8 configuraciones sobre el train |
| `evidencias/07-pruebas-automatizadas.txt` | Suite de pytest: 20 pruebas que pasan |
| `evidencias/08-rollback-alias.txt` | Rollback por alias en el clúster: de v2 a v1 y de vuelta a v2, con 0 respuestas distintas de 200 durante cada reinicio y una sola versión sirviendo en cada fase |
| `evidencias/09-caida-mlflow.txt` | Caída del registro: con MLflow en 0 réplicas las inferencias siguen en 200, el pod nuevo queda fuera del Service y se recupera al volver MLflow |

## Documentación

- [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md): arquitectura, decisiones, trazabilidad del modelo desplegado, diseño del drift, retraso de etiquetas, operación (rollback y caída de MLflow) y pendientes conocidos.
- [`docs/REPARTO.md`](docs/REPARTO.md): reparto de trabajo (proyecto individual).
- [`docs/DEFENSA.md`](docs/DEFENSA.md): guion de la demostración en vivo.
