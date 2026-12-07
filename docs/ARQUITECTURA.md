# Arquitectura y decisiones

## 1. Vista general

```mermaid
flowchart LR
    subgraph local["Máquina de desarrollo"]
        G["credito/datos.py<br/>generador con semilla 42"] --> E["credito/entrenar.py<br/>8 runs"]
        E -->|"runs, métricas, modelo"| ML["mlflow server<br/>SQLite + artefactos por proxy<br/>mlflow-store/"]
    end
    ML -->|"COPY mlflow-store/"| IM["imagen credito-mlflow:1.2.0"]
    subgraph k8s["Kubernetes (Docker Desktop) · namespace credito-mlops"]
        MS["Deployment mlflow (1)<br/>Service ClusterIP :5000"]
        A1["pod credito-api"]
        A2["pod credito-api"]
        A3["pod credito-api"]
        SVC["Service LoadBalancer<br/>localhost:8095"]
        SVC --> A1 & A2 & A3
        A1 & A2 & A3 -->|"models:/credito-riesgo@produccion"| MS
    end
    IM --> MS
    IA["imagen credito-api:1.2.0<br/>FastAPI + UI"] --> A1 & A2 & A3
    U["Navegador / curl"] -->|"/, /info, /predict"| SVC
```

Al arrancar, cada pod de la API resuelve el alias `produccion` contra el servidor de MLflow del clúster, una sola vez, y carga esa versión exacta (`models:/credito-riesgo/2`). Así, lo que informa `/info` es siempre lo que está cargado, aunque el alias se mueva durante el arranque. Recién entonces responde `/health` con 200; hasta ese momento la readinessProbe lo mantiene fuera del Service.

**El almacén de MLflow del clúster es una instantánea.** La imagen `credito-mlflow` copia `mlflow-store/` en el momento del build y el pod no tiene volumen persistente. Por eso:

- lo que se cambie en el MLflow local después del build no llega al clúster hasta reconstruir y redesplegar la imagen;
- lo que se cambie dentro del clúster se pierde si se reinicia el pod de MLflow;
- si se movió el alias en el clúster y después se reinicia MLflow, los pods de la API que ya corrían siguen con la versión movida, pero uno nuevo (autorreparación o escalado) carga la del alias original: el Service quedaría sirviendo dos versiones a la vez. `scripts/rollback_demo.sh` verifica en cada fase que todas las réplicas sirvan una sola versión.

Para el alcance del proyecto (una versión desplegada, demostración local) es suficiente. En producción, el almacén iría en una base de datos y un bucket externos, o al menos en un PersistentVolumeClaim.

## 2. Trazabilidad del modelo desplegado

| Dato | Valor |
|---|---|
| Modelo registrado | `credito-riesgo` |
| Versión desplegada | **2**, alias `produccion` |
| Run de origen | `784a681b3e4947049aa038fae7a8f86a` en el experimento `credito-riesgo` |
| Configuración | `gradient_boosting_n_estimators=150_learning_rate=0.1_max_depth=2` |
| Código de entrenamiento | `credito/entrenar.py` y `credito/datos.py` del commit `9140330`, sin cambios hasta la entrega. Los runs se crearon antes del primer commit, por eso no tienen el tag `mlflow.source.git.commit`. |
| Métricas en test (30 %) | ROC AUC 0,9025 · F1 0,7371 · accuracy 0,844 |
| Versión de referencia | 1, alias `baseline`, run `8b721a03a90c463eb10b1aebce5a5f03` (regresión logística, C = 0,1, ROC AUC 0,8774) |
| Referencia que usa el servicio | `models:/credito-riesgo@produccion` (variables `MODELO_NOMBRE` y `MODELO_ALIAS` en `k8s/20-api.yaml`) |

`GET /info` devuelve `version`, `uri_cargada`, `run_id` y `pod`, así que la trazabilidad se puede verificar contra el clúster sin abrir MLflow.

**Los identificadores son los de la corrida entregada.** Quien clone el repositorio y vuelva a entrenar va a obtener otros `run_id`, aunque con las mismas métricas al cuarto decimal (semilla 42). Para ver exactamente estos runs, versiones y alias, el almacén de esa corrida está publicado como release del repositorio (`almacen-v1.1.0`, 5,8 MB, SHA-256 verificado por `scripts/descargar_almacen.sh`). La captura `evidencias/capturas/01c-mlflow-run-produccion.png` muestra el run enlazado a `credito-riesgo v2`, y `02-mlflow-registro.png` muestra los dos alias.

## 3. Decisiones

| # | Decisión | Alternativas descartadas | Por qué |
|---|---|---|---|
| D1 | **Datos sintéticos** con generador de semilla fija | Dataset público (German Credit, Give Me Some Credit) | La consigna recomienda un dataset público y admite uno simple si el equipo genera artificialmente los escenarios de deriva. Este proyecto se aparta de esa recomendación y usa datos completamente sintéticos: con la regla de la etiqueta explícita se pueden inyectar data drift y concept drift controlados, y cada lote es reproducible. Son 5.000 registros y 7 variables de entrada: 4 continuas, 1 discreta y 2 categóricas. |
| D2 | **Métrica principal: ROC AUC** | Accuracy | La mora ronda el 32 %. AUC no depende del umbral de decisión y es la métrica habitual para ordenar riesgo. F1 se registra como métrica secundaria. |
| D3 | **Elegir por AUC entre 8 configuraciones** de 3 familias | Un solo algoritmo con grid | Comparar familias muestra en la vista de comparación de MLflow por qué gana gradient boosting: 0,9025 contra 0,894 del mejor random forest y 0,877 de la logística. La logística queda registrada como `baseline`, la versión de vuelta atrás. **Limitación y control:** la elección se hizo sobre el mismo test con el que se informa la métrica, así que 0,9025 es algo optimista. La diferencia con el segundo (0,8997) no es significativa: con bootstrap pareado sobre las mismas 1.500 filas de test es 0,0028, con un IC95 de −0,0005 a 0,0061, que incluye el 0. Por eso se repitió la comparación con validación cruzada de 5 particiones sobre el train, en el experimento `credito-seleccion-cv` (`evidencias/06-seleccion-cv.txt`). La misma configuración gana: AUC medio 0,8988, con desvío entre particiones de 0,0135 y error estándar de la media de ≈ 0,006. La segunda (0,8957) queda dentro de un error estándar y es más compleja, así que la elección se sostiene. El error estándar con `desvío/√5` subestima algo, porque las particiones comparten datos de entrenamiento; para la regla de un error estándar alcanza. |
| D4 | **Servidor de MLflow propio dentro del clúster**, imagen con el almacén copiado | Montar el modelo como archivo; registry externo | La consigna pide que el servicio consuma el registro por referencia y no una ruta suelta. Con `--serve-artifacts` las URI son `mlflow-artifacts:`, válidas tanto en local como en el clúster. |
| D5 | **Alias** en lugar de stages | Stages `Production` y `Staging` | MLflow 3 deprecó los stages. El alias permite promover una versión moviendo un puntero en el registro que usa el clúster, sin reconstruir la imagen de la API; después se reinician los pods. El procedimiento está en la sección 7. |
| D6 | **3 réplicas, `maxUnavailable: 0`, readinessProbe, startupProbe y livenessProbe sobre `/health`** | Sin sondas; liveness con retardo fijo | Un pod sin modelo cargado no recibe tráfico, y una actualización nunca baja de 3 réplicas listas. La startupProbe da hasta 90 s para cargar el modelo antes de que cuente la liveness. MLflow también tiene liveness. Durante la autorreparación no hubo respuestas distintas de 200 ni en `/health` ni en `POST /predict` (`evidencias/03-k8s-demostraciones.txt`). Al terminar, cada pod de la API espera 5 s (`preStop`) para que el Service deje de enviarle pedidos antes de cerrarse; el rollback mide los códigos durante cada reinicio escalonado (`evidencias/08-rollback-alias.txt`). |
| D7 | **Service LoadBalancer en el puerto 8095** | NodePort; Ingress | Docker Desktop expone el LoadBalancer en `localhost`, así que la UI y las pruebas del anfitrión pasan por el Service real. |
| D8 | **Imágenes cargadas en el nodo con `ctr images import`** | Registry local | El Kubernetes de Docker Desktop corre como clúster kind y no ve las imágenes locales de Docker. Importarlas evita montar un registry. |
| D9 | **Base `python:3.12.16-slim` fijada por digest, lock completo para Linux y usuario no root** | `latest`; `pip install mlflow` sin versión | Reproducibilidad: misma base y mismas 288 líneas de dependencias en cada build, con `mlflow==3.18.0` fijado. |
| D10 | **`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` y `--workers 1`** en el servidor del clúster | Valores por defecto | Por defecto, MLflow 3 levanta consumidores de tareas que llevaban el pod a unos 2 GiB y lo terminaban por OOMKilled. Sin ellos usa unos 358 MiB. |
| D11 | **Modelo serializado con skops** y `skops_trusted_types=["sklearn.tree._tree.Tree"]` | pickle | MLflow 3 serializa con skops y exige declarar los tipos confiables. Se declaró solo el árbol de scikit-learn que necesita el gradient boosting. |

## 4. Data drift

**Referencia:** el conjunto de referencia del entrenamiento (`datos/referencia.csv`, 5.000 filas, semilla 42). Incluye también el 30 % de test, que sale de la misma distribución: con más filas, la estimación de cada distribución es más estable, y la partición train/test no cambia el origen de los datos. **Lote:** 500 solicitudes sin etiqueta. Antes de comparar, el lote se valida contra el esquema de la referencia: tienen que estar las 7 variables y cada una se convierte al tipo de la referencia. Sin ese paso, un `plazo_meses` leído como `24.0` contaría como una categoría nueva y daría un falso rojo.

| Tipo de variable | Variables | Prueba | Umbral | Por qué |
|---|---|---|---|---|
| Continua | ingreso_mensual, deuda_actual, antiguedad_laboral, monto_solicitado | Kolmogorov-Smirnov de dos muestras | p < 0,05 / 4 = **0,0125** | No supone una distribución y compara la forma completa, no solo la media. Las cuatro son asimétricas (gamma o exponencial). La corrección de Bonferroni mantiene en 5 % la probabilidad de una falsa alarma entre las cuatro pruebas. |
| Discreta o categórica | plazo_meses (7 valores), tipo_empleo, proposito | PSI | PSI > **0,10** | KS no es válido con tantos valores repetidos. El PSI mide cuánto se movió cada categoría. 0,10 es el límite habitual en riesgo crediticio entre "estable" y "cambio moderado", y 0,25 marca un cambio importante (Siddiqi, 2006). El PSI es un índice, no una prueba de hipótesis: con la calibración de abajo se validó su **tasa de falsas alarmas**, no su potencia. Con lotes de 500 solo detecta cambios grandes: si solo sube el empleo informal, de 12 a 24 % (el doble) da rojo en el 40 % de los lotes y de 12 a 18 % en ninguno (`potencia_psi_tipo_empleo` en la calibración). Decidir las discretas con chi-cuadrado y Bonferroni sobre las 7 pruebas las haría más sensibles; queda como mejora declarada en la sección 7. El p-valor de chi-cuadrado se informa aparte (`chi2_p_informativo`) como dato, sin corrección por comparaciones múltiples, y no decide la alerta. |

**De dónde salen los números y cómo se comprobaron.** `python -m credito.drift --calibrar` simula 200 lotes del mismo origen y 200 derivados:

- **Falsas alarmas:** 3,5 % de los lotes del mismo origen da rojo (7 de 200), por debajo del 5 % buscado. Con 200 lotes es una estimación gruesa: su intervalo de confianza al 95 % va de 1,7 % a 7,0 % (Wilson), así que el 5 % no está descartado.
- **Detección:** el 100 % de los lotes derivados da rojo. El escenario es grande (recesión, abajo); la potencia ante cambios chicos se discute en la tabla.
- **Potencia ante un cambio chico:** subiendo solo el empleo informal, 12 → 18 % no se detecta y 12 → 24 % se detecta en el 40 % de los lotes.
- **Margen del PSI:** el percentil 99 del PSI en lotes sanos es 0,038 (plazo), 0,019 (empleo) y 0,026 (propósito). El umbral de 0,10 está lejos del ruido normal, y por eso mismo es poco sensible.

**Escenario inyectado (recesión):** ingresos × 0,75, montos × 1,30 y el empleo informal sube del 12 al 30 %. Resultado sobre el lote derivado (`evidencias/04-data-drift.txt`):

- **Rojo:**
  - ingreso_mensual: KS 0,268;
  - monto_solicitado: KS 0,178;
  - tipo_empleo: PSI 0,217.
- **Sin alerta:** deuda, antigüedad, plazo y propósito, las variables que no se tocaron.

**Automatización** (`tests/test_data_drift.py`):

- `test_lote_sin_data_drift` es la prueba operativa sobre el lote de producción, elegido con la variable `LOTE`. Pasa con el lote del mismo origen y falla con el derivado, e informa en el mensaje qué variables dispararon.
- Otras pruebas verifican el detector en sí, así que una regresión que lo deje siempre en verde hace fallar la suite:
  - verde con el lote del mismo origen, y rojo con el derivado exactamente en las 3 variables tocadas;
  - que leer el CSV con otros tipos no genere falsas alarmas;
  - que un lote sin una variable falle con un mensaje claro.
- `python -m credito.drift --lote <csv>` devuelve código 1 si el estado es rojo, así que sirve como paso de un pipeline. La suite completa está en `evidencias/07-pruebas-automatizadas.txt`: 20 pruebas que pasan.

## 5. Concept drift y criterio de reentrenamiento

**Simulación:** 24 lotes semanales de 500 solicitudes, con las entradas siempre de la misma distribución. Lo que cambia es la regla que genera la mora:

| Lotes | Regla |
|---|---|
| 1 a 8 | Original |
| 9 a 14 | Transición gradual (mezcla lineal) |
| 15 a 24 | Nueva |

En la regla nueva:

- la carga financiera pesa menos;
- la antigüedad deja de proteger;
- el riesgo pasa a depender del plazo y del propósito.

La tasa de mora se mantuvo cerca del 32 % a propósito: cambia la relación entrada-salida, no la prevalencia.

**Métrica:** ROC AUC del modelo `@produccion` en cada lote, con la etiqueta real. Gráfica temporal en `evidencias/05-concept-drift.png`.

**Criterio de reentrenamiento:** se dispara la alarma cuando el AUC del lote cae por debajo de `media_base − 3·σ_base` durante **3 lotes consecutivos**.

- `media_base` y `σ_base` salen de 50 lotes del mismo origen: 0,8927 y 0,0171. El umbral queda en **0,8414**.
- Con 3σ, si el AUC por lote fuera normal, un lote sano caería debajo con una probabilidad cercana al 0,1 %. Pero el AUC por lote es asimétrico, con cola izquierda, así que la cuenta normal subestima esa probabilidad. Por eso se exigen 3 lotes seguidos, que evita reaccionar a una semana ruidosa.
- Como esa cuenta supone normalidad e independencia, la tasa de falsas alarmas del criterio completo también se midió de forma empírica. Se corrieron 100 series sanas de 24 lotes (sin cambio de concepto) y la alarma saltó en **0 de 100** (cota superior al 95 %: 3 % por serie).

**Resultado:**
- los lotes 1 a 10 quedan sobre el umbral, incluidos 9 y 10, ya en transición;
- el lote 11 es el primero debajo (0,839);
- la alarma salta en el **lote 13** (AUC 0,686, F1 0,453): 4 lotes después del inicio de la transición (lote 9) y 2 después del primer lote bajo el umbral;
- con la regla nueva el AUC queda entre 0,42 y 0,53, nivel de azar.

La corrida se registra en MLflow (experimento `credito-monitoreo`, run `concept-drift-24-lotes`, id `c99626fe40194b73b62b61e50c38b429`; hay otro run anterior con el mismo nombre, de una primera corrida, que no es el que cita la evidencia), con la métrica por lote y la gráfica como artefacto. `python -m credito.concepto` sale con código 1 cuando se dispara la alarma, así que también sirve como paso de un pipeline.

**Automatización** (`tests/test_concept_drift.py`, sin MLflow):

- el criterio se prueba con series sintéticas: bajones aislados o dos lotes seguidos no disparan la alarma, y tres sí;
- una prueba de punta a punta entrena el modelo en el momento, calibra el umbral con una serie sana y verifica en **otra** serie sana independiente que no haya alarma (si se verificara sobre la misma serie, el verde no podría fallar); después la dispara cuando la regla cambia.

**Señales sin etiqueta.** Las dos señales que no necesitan etiqueta no ven este cambio, que es lo esperable en concept drift puro:

- el **PSI del score** queda entre 0,005 y 0,038 en los 24 lotes;
- el **data drift** sale verde en todos los lotes menos el 13.

El rojo del lote 13 es una falsa alarma de KS. Coincide con el lote de la alarma, pero su tasa (1 de 24, 4 %) es la calibrada (3,5 %). Lo que lo distingue del resto es que no se repite.

## 6. Retraso de etiquetas

En crédito la etiqueta `moroso` llega tarde: una cuota impaga se confirma a los 30, 60 o 90 días, según la definición de default. Mientras tanto, el AUC del criterio anterior no se puede calcular. Qué haríamos:

1. **Monitorear lo que sí está disponible de inmediato:**
   - data drift de las entradas (sección 4);
   - PSI de la distribución del score;
   - tasa de aprobación y tasa de mora predicha.

   Si se mueven, se abre una revisión **antes** de tener etiquetas. Este proyecto muestra su límite: en concept drift puro las entradas y el score no cambian. Por eso son una alerta temprana y no un sustituto.
2. **Usar etiquetas tempranas como proxy:** atraso a 7 o 15 días, primera cuota impaga. Llegan antes que el default a 90 días y suelen estar muy correlacionadas con él.
3. **Medir con etiquetas a medida que maduran:** cada lote se evalúa cuando su cohorte cumple el plazo de la definición, y el criterio de 3 lotes consecutivos se aplica sobre cohortes maduras. El retraso de la alarma es el plazo de maduración más los 3 lotes.
4. **Reservar una muestra de control:** un pequeño porcentaje de solicitudes se revisa en forma manual o se etiqueta con prioridad, para tener una estimación del desempeño con menos retraso.
5. **Responder sin esperar al modelo nuevo:**
   - si las señales tempranas y las etiquetas parciales coinciden, se vuelve al `baseline` moviendo el alias (procedimiento en la sección 7) o se endurece el umbral de decisión;
   - mientras tanto se junta el lote etiquetado para reentrenar;
   - el modelo nuevo se registra como versión 3 y se promueve moviendo `produccion`.

## 7. Operación y seguridad

**Volver a la versión anterior (rollback).** El alias se mueve en el registro que usa el clúster, no en el MLflow local:

```bash
kubectl -n credito-mlops port-forward svc/mlflow 5001:5000 &
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -c "from mlflow.tracking import MlflowClient; MlflowClient().set_registered_model_alias('credito-riesgo', 'produccion', 1)"
kubectl -n credito-mlops rollout restart deploy/credito-api
curl -s localhost:8095/info      # version 1, run 8b721a03…
```

`scripts/rollback_demo.sh` lo ejecuta de punta a punta, de v2 a v1 y de vuelta a v2 (`evidencias/08-rollback-alias.txt`). En cada fase, 30 consultas a `/info` verifican que todas las réplicas sirvan una sola versión, y durante cada reinicio escalonado se mandan inferencias continuas y se cuentan las respuestas distintas de 200. Como el almacén del clúster es una instantánea (sección 1), el cambio de alias se pierde si se reinicia el pod de MLflow. Para que quede fijo, se mueve el alias en el almacén local y se reconstruye y redespliega la imagen de MLflow.

**Si MLflow se cae:**

- Los pods de la API que ya están corriendo siguen sirviendo, porque tienen el modelo en memoria.
- Un pod nuevo (por autorreparación, escalado o rollout) no puede cargar el modelo y no recibe tráfico. El cliente de MLflow reintenta cada pedido HTTP por su cuenta (7 reintentos con espera creciente, unos 4 minutos), así que en una caída sostenida el primer intento de carga dura más que la startupProbe: a los 90 s Kubernetes reinicia el contenedor y repite con espera creciente (CrashLoopBackOff) hasta que el registro responda. El bucle de 30 intentos de `cargar_modelo` solo actúa ante fallas rápidas.
- MLflow tiene livenessProbe: si se cuelga, Kubernetes lo reinicia.
- Está demostrado en `scripts/caida_mlflow.sh` (`evidencias/09-caida-mlflow.txt`): con MLflow en 0 réplicas, 40 de 40 inferencias respondieron 200; el pod nuevo quedó `0/1` y fuera de los endpoints del Service; al volver MLflow (unos 45 s después) se recuperó sin reiniciarse, porque su primer intento de carga, con los reintentos internos del cliente de MLflow, todavía estaba en curso.
- El punto único de falla es aceptable para una réplica de demostración. En producción, el registro tendría alta disponibilidad, o la imagen de la API incluiría una copia del modelo como respaldo.

**Seguridad:**

- La API valida la entrada con pydantic: tipos, cotas superiores e inferiores, categorías cerradas, plazos limitados a los que existen en el entrenamiento, todos los campos obligatorios, ningún campo desconocido y sin infinitos ni NaN.
  - Un campo mal escrito (`tipo_emplo`) devuelve 422. En la versión 1.1.0 caía en silencio al valor por defecto y podía cambiar la decisión.
  - Una entrada fuera de rango devuelve 422 y nunca 500 (`tests/test_api.py`, `evidencias/02-docker-contenedor.txt`).
  - El error 422 no repite el valor recibido.
- Los dos contenedores corren con un usuario no root (uid 10001). El servidor de MLflow además restringe `--allowed-hosts`.
- El repositorio no contiene secretos. El almacén `mlflow-store/` queda fuera de git: se regenera con `python -m credito.entrenar` o se descarga con `scripts/descargar_almacen.sh`.

**Pendientes conocidos, fuera del alcance:**

- Las imágenes pesan unos 1,3 GB porque la API instala el mismo lock que el servidor de MLflow; un lock propio con `mlflow-skinny` la achicaría.
- Faltan `securityContext` explícitos en los Deployments (`runAsNonRoot`, `allowPrivilegeEscalation: false`).
- El servidor de MLflow del clúster no tiene autenticación ni NetworkPolicy: cualquiera con acceso al namespace puede mover el alias. Es ClusterIP, sin exposición externa.
- El almacén del clúster no tiene PersistentVolumeClaim (sección 1).
- Las imágenes usan un tag de versión sin fijar el digest en los manifiestos; si se reconstruye con el mismo tag, `kubectl apply` no las cambia. Por eso cada cambio sube la versión (1.2.0).
- `scripts/mlflow_local.sh` usa el puerto 5000 fijo; para levantar un segundo servidor hay que llamar a `mlflow server` con otro `--port`.
- Las capturas de MLflow y el almacén publicado muestran la ruta local del autor (`mlflow.source.name`) y su nombre de usuario; no hay secretos.
- Data drift de las discretas: pasar a chi-cuadrado con Bonferroni sobre las 7 pruebas para ganar sensibilidad ante cambios chicos (sección 4).
- El despliegue se probó en el Kubernetes de Docker Desktop. En kind, minikube o k3d cambia el paso de carga de imágenes (ver README).
- El entorno local (`requirements-dev.txt`) fija las dependencias directas, no las transitivas; las imágenes sí usan el lock completo. Las métricas se reprodujeron igual desde un clon limpio.
- `entrenar.py` registra las versiones con `runs:/<run>/modelo`, y MLflow 3 emite un aviso porque el modelo vive como "logged model". El run queda enlazado igual a cada versión; usar `model_info.model_uri` evitaría el aviso.
- Si se agotan los reintentos contra un MLflow colgado (no caído), la startupProbe (90 s) puede reiniciar el pod antes que el propio proceso: el resultado es el mismo, un CrashLoopBackOff hasta que MLflow responda.

## 8. Referencias

- Consigna del proyecto final, MIAV1E514.
- [CLASE] Sesión 5 | 02:49:07 | https://www.youtube.com/watch?v=1f3l-G8vIH8&t=10147s: MLflow como herramienta MLOps más usada.
- [CLASE] Sesión 6 | 01:51:48 | https://www.youtube.com/watch?v=-ilCsW1cM_s&t=6708s: el entorno tiene que ser replicable.
- [CLASE] Sesión 6 | 02:34:00 | https://www.youtube.com/watch?v=-ilCsW1cM_s&t=9240s: semilla 42.
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley. Umbrales de PSI.
- Documentación de MLflow 3: Model Registry y alias, `mlflow server --serve-artifacts`.
