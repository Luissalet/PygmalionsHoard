# Pygmalion en Faustus

El catálogo MCP reúne entrenamiento, evaluación y controles de los módulos. Consultarlo no activa los motores. Activa Entrenamiento o Evaluación cuando corresponda a la tarea.

- Las direcciones de familia llevan a detalles de conjuntos de datos, modelos, trabajos y ejecuciones. Las versiones de conjuntos de datos, ejecuciones, suites y casos permiten copiar su dirección. Los elementos compatibles muestran «Relacionado en la familia».
- `job_finish` cierra un entrenamiento antes de tiempo y se queda con su mejor adaptador; `job_cancel` lo para y `job_resume` lo sigue donde estaba.
- El revisor (`reviews_build`, `reviews_score`, `reviews_train`, `reviews_report`) aprende de las revisiones del Ágora qué entrega volverá con cambios. `reviews_predict` da la probabilidad y el motivo de una entrega; `reviews_serve` elige qué sistema contesta o lo apaga. Es una nota: el veredicto sigue siendo de quien revisa.
- `verdict_compare` mide predictores de sí o no contra respuestas conocidas, con intervalos, calibración y la diferencia con una base.
- En Trajes, `pygmalion_suit_eval_score` y `pygmalion_suit_eval_get` incluyen `check_changes` en la puntuación. Cada caso y criterio indica las repeticiones que el candidato pierde o recupera frente al actual. Los casos de construcción quedan fuera y los pendientes y las repeticiones sin pareja se cuentan aparte.
- En Evaluación, `run_regression_suite` convierte los fallos evaluados de una ejecución en una suite editable. Usa la selección de modelo si se indica y conserva los enunciados, referencias y comprobadores guardados. Devuelve la ficha de la suite creada.
- En Entrenamiento, `dataset_build_suite` crea o reutiliza una suite con los registros de evaluación de una versión. La suite contiene la dirección de esa versión y se puede preparar sin ejecutar un modelo.
- `dataset_from_file` crea un conjunto con una tabla (CSV, TSV, JSON) o un texto, sin elegir nada: busca las columnas por su nombre y numera el nombre si está cogido. Enciende Entrenamiento si está apagado. Es lo que usa el Hub para llevar aquí cosas de otras apps (`x-family.materials`).
- `dataset_export` devuelve los registros de entrenamiento o evaluación de una versión en JSONL. La interfaz descarga la partición completa y la herramienta admite paginación.
- El detalle de una ejecución permite preparar otra con la selección y los ajustes guardados. Las herramientas `run_status` y `run_start` ofrecen esos datos y el arranque por MCP.
- `dataset_memory_search` recupera extractos con sus direcciones de origen. `dataset_publish` envía una ficha de la versión con su dirección, tipo, huella y recuentos, sin enviar los registros.
- `run_report_targets` lista los proyectos disponibles y los informes vinculados a una ejecución. `run_report_save` guarda un resumen Markdown en el proyecto y devuelve su dirección de familia.
- Cada caso de evaluación tiene una dirección de familia. Desde una fila de resultados se llega al caso y se vuelve a la misma medición.
- Los resultados guardados pueden descargarse en CSV o JSON mediante `run_results_export`.

Los argumentos de las herramientas están en [la documentación de la API](docs/API.md) y [la API de evaluación](docs/evaluation/API.md).
