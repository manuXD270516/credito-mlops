# Guion de la demostración en vivo

Orden sugerido. Cada paso dice qué mostrar y qué decir.

## 0. Preparación (antes de la defensa)

```bash
bash scripts/mlflow_local.sh            # terminal 1: MLflow en http://127.0.0.1:5000 (fuente del registro)
kubectl -n credito-mlops get pods       # el clúster ya desplegado (bash scripts/desplegar_k8s.sh)
```

## 1. MLflow (Fase 1)

1. **Abrir el experimento.** Abrí <http://127.0.0.1:5000> → *Experiments* → `credito-riesgo`. Hay 8 runs; el nombre de cada uno es el algoritmo y sus hiperparámetros. Todos usan el mismo dataset (`referencia-semilla-42`, logueado como input) y la misma partición 70/30 estratificada con semilla 42.
2. **Ordenar y filtrar.**
   - Ordená con *Sort* → `roc_auc`, descendente.
   - Filtrá, por ejemplo, con `metrics.roc_auc > 0.89` o `params.algoritmo = "gradient_boosting"`.
3. **Comparar.**
   - Seleccioná los 8 runs y pulsá *Compare*.
   - En las coordenadas paralelas, gradient boosting queda arriba en `roc_auc`. La configuración más chica (150 árboles de profundidad 2) supera a la más grande (400 de profundidad 4): 0,9025 contra 0,8938.
   - La logística es estable ante C, entre 0,8773 y 0,8774, y queda como `baseline`.
4. **Model Registry.**
   - Abrí *Models* → `credito-riesgo`: versión 2 con alias `produccion` y versión 1 con alias `baseline`.
   - Abrí la versión 2: el *source run* es `784a681b…`.
   - **Ojo:** este es el MLflow local, la fuente del registro. El clúster usa una copia (instantánea dentro de la imagen `credito-mlflow`). La correspondencia se prueba con `curl -s localhost:8095/info` (versión 2, run `784a681b…`). Si piden mover el alias en vivo, hacerlo en el MLflow del clúster: `kubectl -n credito-mlops port-forward svc/mlflow 5001:5000` y <http://127.0.0.1:5001>.

## 2. Contenedor (Fase 2)

Mostrá `docker/api.Dockerfile`:
- base fijada por digest;
- `requirements.txt` con `mlflow==3.18.0`;
- usuario no root;
- `HEALTHCHECK`.

Opcional, en vivo: `bash scripts/probar_contenedor.sh`, unos 30 s.

## 3. Kubernetes (Fase 3)

```bash
kubectl -n credito-mlops get pods -o wide                                   # 3 réplicas Running
for i in $(seq 1 10); do curl -s localhost:8095/info | grep -o '"pod":"[^"]*"'; done   # balanceo
kubectl -n credito-mlops delete pod <uno-de-los-pods> ; kubectl -n credito-mlops get pods -w   # autorreparación
kubectl -n credito-mlops scale deploy/credito-api --replicas=5 ; kubectl -n credito-mlops get pods   # escalado
kubectl -n credito-mlops scale deploy/credito-api --replicas=3
curl -s localhost:8095/info      # versión 2 y run 784a681b… desde el clúster
```

La UI está en <http://localhost:8095>. Muestra el pod que atendió cada predicción.

## 4. Drift (Fase 4)

```bash
bash scripts/data_drift.sh       # verde con el mismo origen, rojo con el derivado
python -m credito.concepto       # gráfica temporal y alarma en el lote 13
```

Para justificar umbrales y retraso de etiquetas, ver [`docs/ARQUITECTURA.md`](ARQUITECTURA.md), secciones 4 a 6.

Opcional, para la pregunta de la caída del registro: `bash scripts/caida_mlflow.sh`, unos 3 minutos (`evidencias/09-caida-mlflow.txt`).

## Preguntas probables

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué un alias y no un stage? | MLflow 3 deprecó los stages. Mover el alias promueve una versión sin reconstruir imágenes. |
| ¿Cómo vuelvo a la versión anterior? | Se mueve el alias en el MLflow **del clúster** (con port-forward a `svc/mlflow`) a la versión 1 y después `kubectl rollout restart deploy/credito-api`. Está probado en vivo en `bash scripts/rollback_demo.sh` (`evidencias/08-rollback-alias.txt`). Como el almacén del clúster es una instantánea, para que el cambio sobreviva a un reinicio de MLflow hay que reconstruir su imagen. Ojo en vivo: si la livenessProbe reinicia el pod de MLflow, el alias vuelve al de la imagen. |
| ¿Qué pasa si MLflow se cae? | Los pods que ya cargaron el modelo siguen sirviendo, porque lo tienen en memoria. Un pod nuevo no puede cargar el modelo y no recibe tráfico. El cliente de MLflow reintenta cada pedido unos 4 minutos, así que en una caída larga la startupProbe (90 s) reinicia el contenedor con espera creciente (CrashLoopBackOff) hasta que MLflow vuelva. En la evidencia, MLflow volvió antes y el pod se recuperó sin reiniciarse. MLflow tiene livenessProbe, así que si se cuelga se reinicia solo. Está demostrado en `evidencias/09-caida-mlflow.txt`. |
| ¿No es optimista el AUC de 0,9025? | Sí: se eligió sobre el mismo test. Por eso se controló con validación cruzada sobre el train (`credito-seleccion-cv`). La misma configuración gana (AUC medio 0,8988; desvío entre particiones 0,0135, error estándar ≈ 0,006). Además, la diferencia con el segundo en el test es 0,0028 con IC95 pareado de −0,0005 a 0,0061: no es significativa. |
| ¿Por qué los primeros commits tienen la misma hora? | El código se desarrolló y probó fuera del repositorio y se subió por fases. El historial lo dice tal cual (`docs/REPARTO.md`), y las correcciones de la validación están en commits aparte. |
| ¿Por qué KS y no PSI en las continuas? | KS no necesita discretizar y compara la distribución completa. El PSI depende de los cortes elegidos. |
| ¿Por qué Bonferroni? | Son 4 pruebas KS por lote. Sin corrección, la probabilidad de al menos una falsa alarma sube a cerca del 19 %. El lote del mismo origen da p de 0,040 y 0,017 en dos variables: sin corrección sería rojo, con corrección (0,0125) queda verde. |
| ¿El PSI detecta cambios chicos? | No con lotes de 500: duplicar la proporción de informales (12 → 24 %) da rojo en el 40 % de los lotes, y 12 → 18 % no se detecta (está en la calibración). Se validó su tasa de falsas alarmas, no su potencia. La mejora es decidir las discretas con chi-cuadrado y Bonferroni (ARQUITECTURA §4 y §7). |
| ¿Qué pasa si escribo mal un campo? | Desde la versión 1.2.0, 422: los campos son obligatorios y no se aceptan desconocidos. En 1.1.0, `tipo_emplo` caía al valor por defecto y la decisión podía cambiar; lo encontró la revisión multiagente del proyecto (ver la declaración de uso de IA). |
| ¿Hay dos runs de concept drift? | Sí: el vigente es `c99626fe…`, el que cita `evidencias/05-concept-drift.txt`; el otro es de una primera corrida. |
| ¿Por qué la alarma tarda 3 lotes? | Es el costo de no reaccionar al ruido: con 1 lote, una semana mala dispararía un reentrenamiento. |
| ¿Por qué no lo detecta el data drift? | Las entradas no cambiaron, cambió la regla. Hacen falta etiquetas; mientras no llegan se usan proxies (sección 6). |
