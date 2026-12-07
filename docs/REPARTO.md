# Reparto de trabajo

Proyecto **individual**: un solo integrante construyó todos los componentes. El historial de commits del repositorio es la evidencia de ese reparto.

**Sobre el historial.** El código se desarrolló y se probó fuera del repositorio (entrenamiento, imágenes, despliegue y pruebas de drift) y se subió el 2026-12-07 en cinco commits, uno por fase, con pocos segundos de diferencia. Por eso esos commits no muestran el ritmo real de trabajo. Las fechas no se reescribieron. Las correcciones posteriores a la validación del proyecto van en commits separados.

| Componente | Integrante | Archivos principales |
|---|---|---|
| Generador de datos y escenarios de deriva | Manuel Saavedra | `credito/datos.py` |
| Entrenamiento, seguimiento y registro en MLflow | Manuel Saavedra | `credito/entrenar.py`, `credito/seleccion_cv.py`, `scripts/mlflow_local.sh`, `scripts/descargar_almacen.sh`, `registro.json` |
| API de inferencia y UI | Manuel Saavedra | `api/app.py`, `api/static/index.html`, `tests/test_api.py` |
| Imágenes Docker | Manuel Saavedra | `docker/api.Dockerfile`, `docker/mlflow.Dockerfile`, `requirements.txt`, `scripts/construir_imagenes.sh`, `scripts/probar_contenedor.sh` |
| Despliegue en Kubernetes y demostraciones | Manuel Saavedra | `k8s/`, `scripts/desplegar_k8s.sh`, `scripts/demostraciones_k8s.sh`, `scripts/rollback_demo.sh` |
| Data drift | Manuel Saavedra | `credito/drift.py`, `tests/test_data_drift.py`, `scripts/data_drift.sh` |
| Concept drift y criterio de reentrenamiento | Manuel Saavedra | `credito/concepto.py`, `tests/test_concept_drift.py` |
| Documentación y evidencias | Manuel Saavedra | `README.md`, `docs/`, `evidencias/` |

## Uso de herramientas de IA

Se usó un asistente de IA (Claude Code) para:

- redactar código y documentación;
- ejecutar los comandos de entrenamiento, construcción, despliegue y pruebas;
- revisar el resultado con varios agentes evaluadores.

El integrante definió el alcance (dataset, métrica, UI y publicación del repositorio), revisó las salidas y es responsable de defender cada decisión. Las evidencias de `evidencias/` salen de ejecuciones reales.
