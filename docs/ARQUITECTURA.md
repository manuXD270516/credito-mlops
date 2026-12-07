# Arquitectura y decisiones

## 1. Vista general

```mermaid
flowchart LR
    subgraph local["Máquina de desarrollo"]
        G["credito/datos.py<br/>generador con semilla 42"] --> E["credito/entrenar.py<br/>8 runs"]
        E -->|"runs, métricas, modelo"| ML["mlflow server<br/>SQLite + artefactos por proxy<br/>mlflow-store/"]
    end
    ML -->|"COPY mlflow-store/"| IM["imagen credito-mlflow:1.0.0"]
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
    IA["imagen credito-api:1.0.0<br/>FastAPI + UI"] --> A1 & A2 & A3
    U["Navegador / curl"] -->|"/, /info, /predict"| SVC
```

Al arrancar, cada pod de la API resuelve el alias `produccion` contra el servidor de MLflow del clúster. Descarga el modelo de ese registro y recién entonces responde `/health` con 200. Hasta ese momento la readinessProbe lo mantiene fuera del Service.

## 2. Trazabilidad del modelo desplegado

| Dato | Valor |
|---|---|
| Modelo registrado | `credito-riesgo` |
| Versión desplegada | **2**, alias `produccion` |
| Run de origen | `784a681b3e4947049aa038fae7a8f86a` en el experimento `credito-riesgo` |
| Configuración | `gradient_boosting_n_estimators=150_learning_rate=0.1_max_depth=2` |
| Métricas en test (30 %) | ROC AUC 0,9025 · F1 0,7371 · accuracy 0,844 |
| Versión de referencia | 1, alias `baseline`, run `8b721a03a90c463eb10b1aebce5a5f03` (regresión logística, C = 0,1, ROC AUC 0,8774) |
| Referencia que usa el servicio | `models:/credito-riesgo@produccion` (variables `MODELO_NOMBRE` y `MODELO_ALIAS` en `k8s/20-api.yaml`) |

`GET /info` devuelve `version`, `run_id` y `pod`, así que la trazabilidad se puede verificar contra el clúster sin abrir MLflow. La captura `evidencias/capturas/01c-mlflow-run-produccion.png` muestra el run enlazado a `credito-riesgo v2`, y `02-mlflow-registro.png` muestra los dos alias.

## 3. Decisiones

| # | Decisión | Alternativas descartadas | Por qué |
|---|---|---|---|
| D1 | **Datos sintéticos** con generador de semilla fija | Dataset público (German Credit, Give Me Some Credit) | La consigna admite generar la deriva si se justifica. Con la regla de la etiqueta explícita se pueden inyectar data drift y concept drift controlados, y cada lote es reproducible. Son 5.000 registros y 7 variables de entrada: 4 continuas, 1 discreta y 2 categóricas. |
| D2 | **Métrica principal: ROC AUC** | Accuracy | La mora ronda el 32 %. AUC no depende del umbral de decisión y es la métrica habitual para ordenar riesgo. F1 se registra como métrica secundaria. |
| D3 | **Elegir por AUC entre 8 configuraciones** de 3 familias | Un solo algoritmo con grid | Comparar familias muestra en la vista de comparación de MLflow por qué gana gradient boosting: 0,9025 contra 0,894 del mejor random forest y 0,877 de la logística. La logística queda registrada como `baseline`, la versión de vuelta atrás. |
| D4 | **Servidor de MLflow propio dentro del clúster**, imagen con el almacén copiado | Montar el modelo como archivo; registry externo | La consigna pide que el servicio consuma el registro por referencia y no una ruta suelta. Con `--serve-artifacts` las URI son `mlflow-artifacts:`, válidas tanto en local como en el clúster. |
| D5 | **Alias** en lugar de stages | Stages `Production` y `Staging` | MLflow 3 deprecó los stages. El alias permite promover una versión moviendo un puntero, sin reconstruir la imagen de la API: solo hace falta reiniciar los pods. |
| D6 | **3 réplicas, `maxUnavailable: 0` y readinessProbe sobre `/health`** | Sin sondas | Un pod sin modelo cargado no recibe tráfico, y una actualización nunca baja de 3 réplicas listas. En la autorreparación hubo 0 respuestas distintas de 200 en 123 peticiones. |
| D7 | **Service LoadBalancer en el puerto 8095** | NodePort; Ingress | Docker Desktop expone el LoadBalancer en `localhost`, así que la UI y las pruebas del anfitrión pasan por el Service real. |
| D8 | **Imágenes cargadas en el nodo con `ctr images import`** | Registry local | El Kubernetes de Docker Desktop corre como clúster kind y no ve las imágenes locales de Docker. Importarlas evita montar un registry. |
| D9 | **Base `python:3.12.16-slim` fijada por digest, lock completo para Linux y usuario no root** | `latest`; `pip install mlflow` sin versión | Reproducibilidad: misma base y mismas 288 líneas de dependencias en cada build, con `mlflow==3.18.0` fijado. |
| D10 | **`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` y `--workers 1`** en el servidor del clúster | Valores por defecto | Por defecto, MLflow 3 levanta consumidores de tareas que llevaban el pod a unos 2 GiB y lo terminaban por OOMKilled. Sin ellos usa unos 358 MiB. |
| D11 | **Modelo serializado con skops** y `skops_trusted_types=["sklearn.tree._tree.Tree"]` | pickle | MLflow 3 serializa con skops y exige declarar los tipos confiables. Se declaró solo el árbol de scikit-learn que necesita el gradient boosting. |

## 4. Data drift

**Referencia:** el conjunto de entrenamiento (`datos/referencia.csv`, 5.000 filas, semilla 42). **Lote:** 500 solicitudes sin etiqueta.

| Tipo de variable | Variables | Prueba | Umbral | Por qué |
|---|---|---|---|---|
| Continua | ingreso_mensual, deuda_actual, antiguedad_laboral, monto_solicitado | Kolmogorov-Smirnov de dos muestras | p < 0,05 / 4 = **0,0125** | No supone una distribución y compara la forma completa, no solo la media. Las cuatro son asimétricas (gamma o exponencial). La corrección de Bonferroni mantiene en 5 % la probabilidad de una falsa alarma entre las cuatro pruebas. |
| Discreta o categórica | plazo_meses (7 valores), tipo_empleo, proposito | PSI, con chi-cuadrado como apoyo | PSI > **0,10** | KS no es válido con tantos valores repetidos. El PSI mide cuánto se movió cada categoría. 0,10 es el límite habitual en riesgo crediticio entre "estable" y "cambio moderado", y 0,25 marca un cambio importante (Siddiqi, 2006). |

**De dónde salen los números y cómo se comprobaron.** `python -m credito.drift --calibrar` simula 200 lotes del mismo origen y 200 derivados:

- **Falsas alarmas:** 3,5 % de los lotes del mismo origen da rojo, por debajo del 5 % buscado.
- **Detección:** el 100 % de los lotes derivados da rojo.
- **Margen del PSI:** el percentil 99 del PSI en lotes sanos es 0,038 (plazo), 0,019 (empleo) y 0,026 (propósito). El umbral de 0,10 está lejos del ruido normal.

**Escenario inyectado (recesión):** ingresos × 0,75, montos × 1,30 y el empleo informal sube del 12 al 30 %. Resultado sobre el lote derivado (`evidencias/04-data-drift.txt`):

- **Rojo:**
  - ingreso_mensual: KS 0,268;
  - monto_solicitado: KS 0,178;
  - tipo_empleo: PSI 0,217.
- **Sin alerta:** deuda, antigüedad, plazo y propósito, las variables que no se tocaron.

**Automatización:** `tests/test_data_drift.py` es una prueba de pytest parametrizada por la variable `LOTE`:

- pasa con el lote del mismo origen;
- falla con el derivado e informa en el mensaje qué variables dispararon;
- `python -m credito.drift --lote <csv>` devuelve código 1 si el estado es rojo, así que sirve como paso de un pipeline.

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
- Con 3σ, un lote sano cae debajo con probabilidad cercana al 0,1 %.
- Exigir 3 lotes seguidos evita reaccionar a una semana ruidosa. Con lotes independientes, la probabilidad de una falsa alarma queda en el orden de 10⁻⁹.

**Resultado:**
- los lotes 1 a 10 quedan sobre el umbral, incluidos 9 y 10, ya en transición;
- el lote 11 es el primero debajo (0,839);
- la alarma salta en el **lote 13** (AUC 0,686, F1 0,453), tres semanas después del inicio del cambio;
- con la regla nueva el AUC queda entre 0,42 y 0,53, nivel de azar.

La corrida se registra en MLflow (experimento `credito-monitoreo`, run `concept-drift-24-lotes`), con la métrica por lote y la gráfica como artefacto.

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
   - si las señales tempranas y las etiquetas parciales coinciden, se vuelve al `baseline` moviendo el alias, una operación de un minuto, o se endurece el umbral de decisión;
   - mientras tanto se junta el lote etiquetado para reentrenar;
   - el modelo nuevo se registra como versión 3 y se promueve moviendo `produccion`.

## 7. Seguridad y operación

- La API valida la entrada con pydantic: tipos, rangos y categorías cerradas. Una entrada inválida devuelve 422 (`evidencias/02-docker-contenedor.txt`).
- Los dos contenedores corren con un usuario no root (uid 10001). El servidor de MLflow además restringe `--allowed-hosts`.
- El repositorio no contiene secretos. El almacén `mlflow-store/` queda fuera de git y se regenera con `python -m credito.entrenar`.

## 8. Referencias

- Consigna del proyecto final, MIAV1E514.
- [CLASE] Sesión 5 | 02:49:07 | https://www.youtube.com/watch?v=1f3l-G8vIH8&t=10147s: MLflow como herramienta MLOps más usada.
- [CLASE] Sesión 6 | 01:51:48 | https://www.youtube.com/watch?v=-ilCsW1cM_s&t=6708s: el entorno tiene que ser replicable.
- [CLASE] Sesión 6 | 02:34:00 | https://www.youtube.com/watch?v=-ilCsW1cM_s&t=9240s: semilla 42.
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley. Umbrales de PSI.
- Documentación de MLflow 3: Model Registry y alias, `mlflow server --serve-artifacts`.
