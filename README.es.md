<img src="app-icon.png" width="96" alt="">

# Pygmalion's Hoard

Estudio local para adaptar modelos de lenguaje (datasets, entrenamiento LoRA/QLoRA, fusión, cuantización, publicación) con un banco de evaluación incorporado. [English](README.md)

## Qué es

Pygmalion's Hoard prepara datasets, entrena adaptadores LoRA y QLoRA, fusiona adaptadores y modelos completos, amplía la ventana de contexto, convierte a GGUF y cuantiza con una matriz de importancia calculada sobre tus propios textos. Permite comparar resultados y publicar el artefacto que elijas en Ollama o registrarlo como servidor llama.cpp. Los artefactos registrados conservan su linaje y permiten exportar su receta.

Incluye el banco de pruebas de modelos del antiguo Galton's Hoard. Entrenamiento y Evaluación son módulos independientes en un solo proceso, en el puerto 5202 por defecto. Evaluaciones automáticas controla el descubrimiento, las pruebas periódicas y el mantenimiento mientras el módulo Evaluación está activo. Los tres interruptores están desactivados la primera vez. Arranca la app desde Hoard Hub y activa en `/` las funciones que quieras usar. La app recuerda los interruptores y deja los trabajos antiguos en cola para que los reanudes expresamente.

Funciona en tu PC, usa `data/` por defecto, se maneja en el navegador y un asistente puede usarla por MCP. Las páginas de los módulos están en `/training/` y `/evaluation/`.

## Qué hace

### Entrenamiento
- **Datasets.** Fuentes: archivos sueltos, una carpeta, JSONL o CSV, herramientas de otras apps Hoard a través del hub y ejemplos sintéticos escritos por un modelo profesor a partir de tus textos (quedan pendientes hasta que los apruebes). Operaciones ordenadas: eliminación de duplicados exactos y casi exactos, filtros de longitud e idioma, enmascarado o descarte de datos personales (correos, teléfonos, IBAN, tarjetas, DNI/NIE/CIF), con estadísticas, revisión, edición y versiones.
- **Cosas de la familia.** Los conjuntos y los modelos se ven, se llevan como archivo (CSV o JSON; receta o GGUF) y se buscan desde cualquier app Hoard. Una tabla, unas tarjetas de preguntas o un texto de otra app se convierten en un conjunto con `dataset_from_file`: las columnas se encuentran por su nombre y, si el nombre está cogido, se le añade un número.
- **Entrenamiento.** LoRA y QLoRA (4 bits NF4) sobre modelos de lenguaje causales, con pérdida en los turnos del asistente para los chats, empaquetado para texto crudo, evaluación periódica si hay datos de evaluación, puntos de control reanudables, planificación coseno y semilla configurable. `train_plan` estima la memoria de GPU y el tiempo e indica qué GPU permitida tiene memoria suficiente.
- **Fusión.** Un adaptador en su base sin cargar el modelo entero, o varios modelos de la misma arquitectura con linear, SLERP, TIES o DARE, tras una comprobación de compatibilidad.
- **Ampliación de contexto.** Una copia del modelo con escalado RoPE YaRN. Elige un valor predefinido (2×, 4× u 8×) o indica un contexto mayor con `ctx_extend_start`. El estudio estima la memoria de caché KV por longitud de contexto y puede ejecutar una prueba de aguja en un pajar.
- **GGUF y cuantización.** Conversión con el llama.cpp instalado, matriz de importancia en una GPU arrendada, varios tipos de cuantización a la vez (de Q8_0 a IQ3_M) y perplejidad con su error.
- **Evaluación de resultados.** La referencia indicada en `against` tiene prioridad. Cuando el objetivo es medir un ajuste fino, el estudio usa el modelo base de entrenamiento si lo conoce, con la misma cuantización y, si se usó, la misma calibración que en el resultado. La tubería puede generar esa referencia. Si se desconoce esa base o el objetivo es medir una cuantización simple, el estudio usa el ancestro comparable más cercano y devuelve un error si no lo encuentra. El artefacto guarda el veredicto (mejor, peor, sin diferencia clara o sin datos) y el intervalo de la diferencia de puntuación cuando está disponible.
- **Captura.** Con Entrenamiento activo, configura e inicia el proxy de chat-completions en la pantalla Captura. Expone `/capture/v1/chat/completions` y direcciones por sesión para agentes que usen un servidor llama.cpp o vLLM. Registra identificadores de tokens y log-probabilidades cuando están disponibles, construye un árbol de llamadas por sesión y exporta datos de entrenamiento filtrados con máscaras de pérdida y las recompensas registradas.
- **Publicación.** Un Modelfile y `ollama create` con la etiqueta `pyg-<nombre>:<etiqueta>`, o una entrada de servidor llama.cpp en la lista de backends del hub (nunca se arranca sola). Despublicar pide confirmación.
- **Elección de herramientas.** Vuelve a enseñar al modelo pequeño que elige cuáles de las miles de herramientas del asistente necesita cada petición: con los encargos ya resueltos y con peticiones escritas para las herramientas nuevas, y lo mide antes y después con los encargos más recientes. Un botón; el modelo nuevo se pone si mejora y siempre se puede volver al de antes. Ver [docs/ROUTER.md](docs/ROUTER.md).
- **Revisor.** Aprende de las revisiones del Ágora de la familia qué entrega volverá con cambios. Lee las entregas con los cambios que citan, las parte por fecha, mide con las más nuevas modelos sencillos, modelos entrenados y cualquier servidor con log-probabilidades, y enseña si merece la pena usar uno entrenado. El sistema elegido contesta sobre las entregas nuevas con la probabilidad y el motivo; el Hub lo deja como nota, nunca como veredicto. Véase [docs/REVIEWS.md](docs/REVIEWS.md).
- **Trabajos.** Dos carriles, `gpu` y `cpu`. Las tuberías encadenan entrenar, fusionar, convertir, matriz, cuantizar, perplejidad, publicar y evaluar; un fallo detiene el resto y la tubería se puede reanudar. Cancelar un entrenamiento guarda un punto de control; uno en marcha o parado también se puede cerrar antes de tiempo, quedándose con su mejor adaptador y siguiendo con los pasos de después. Los trabajos que se encuentran en marcha tras un reinicio se marcan como interrumpidos.
- **GPU.** Solo se usan las GPU permitidas, siempre mediante un arrendamiento del hub de la familia; las GPU reservadas al dueño del ordenador necesitan confirmación explícita.
- **Linaje.** Base, adaptador, fusionado, variante de contexto, GGUF, matriz y artefactos de Ollama forman un grafo con el hash del dataset, los parámetros y el resumen del entrenamiento.

### Evaluación
- Descubrimiento de modelos (servidores, Ollama, archivos GGUF), suites e importaciones de benchmarks, ejecuciones con reanudación y reutilización de ajustes anteriores, resultados, estadística y comparación, y exportación de resultados a CSV o JSON. Desde un resultado se puede abrir el caso original y volver a ese mismo resultado. El resumen de una ejecución se puede guardar como informe Markdown en un proyecto de la familia. Los fallos evaluados de una ejecución se pueden convertir en una suite de regresión editable. Una versión de un conjunto de datos también puede convertirse en una suite a partir de sus registros de evaluación. Las particiones de entrenamiento y evaluación se descargan como JSONL. El constructor incorpora extractos de la memoria central y cada versión permite publicar su ficha con la procedencia y el recuento de registros.
- Arena, enrutado, prueba de reglas, usuarios simulados, matrices de arneses (también en un eje de idioma español/inglés), un banco de vídeos hecho por código, un banco de encargos que da la misma tarea a varios modelos con tiempo, tokens, coste y una cuadrícula de resultados, un banco de reconstrucción de webs donde los modelos rehacen un sitio que solo pueden mirar con un navegador y se puntúan con SSIM normalizado por captura y comprobaciones guionizadas, y campañas de agentes (WebsiteBench entre ellas, y una arena de persistencia incluida con diez tareas largas y de honestidad con comprobaciones ocultas).
- **Señal de escalado.** En la página Rutas o con `escalation_start` / `escalation_get`, un estudio pregunta a un modelo pequeño una vez a temperatura 0 y k veces con muestreo en los casos de una suite que se comprueban con reglas, agrupa las muestras por respuesta normalizada y usa su entropía semántica (0 si todas coinciden, 1 si todas difieren) como señal para pasar la pregunta a un modelo mayor. Da el AUROC de esa señal frente a los fallos del modelo y, por umbral, qué parte de las preguntas se escala, qué parte de los fallos recoge y cuánto acierta lo que se queda en el pequeño, con un umbral propuesto. Los estudios se guardan en `<data>/escalation/`.
- Comprobaciones de respuesta fuera de una ejecución: fidelidad (afirmación a afirmación frente al contexto), relevancia de la respuesta y similitud con una referencia (ROUGE-L, solapamiento de palabras o razón de caracteres).
- Evaluación de tuberías RAG: mide el recuperador (recall@k, MRR, nDCG), el orden y el corte, y el generador (fidelidad, cobertura, abstención), y atribuye cada caso fallido a la pieza que lo perdió. Evalúa una tubería incorporada, el RAG de documentos de un Faustus en marcha o cualquier tubería detrás de una petición HTTP.
- Evaluación de trajes para Darwin's Hoard: casos con comprobaciones de aceptación ejecutables, tres brazos (herramientas genéricas, traje actual, candidato) y agregados con su dispersión. Compara los criterios por caso y repetición para localizar retrocesos y mejoras aunque no cambie la puntuación conjunta. Exporta los resultados a Darwin's Hoard o a un fichero JSON local.
- **Evaluación de procedimientos para Dorian's Hoard.** `evaluate_procedure_pair` recibe dos procedimientos, casos de prueba (entrada y archivo esperado) y criterios de éxito como referencias a archivos de Atlas. Aplica cada procedimiento a cada entrada con el modelo local a través del Hub y comprueba la respuesta JSON (`eq`, `contains`, `gte` sobre un puntero JSON o un campo con puntos) o, sin criterios, la compara con el archivo esperado. Deja un informe JSON en el proyecto de Atlas del envío y el recibo apunta a esa revisión exacta, con el resultado de A y B en cada caso. Responde `pending` al momento; `family_delivery_get` devuelve el mismo recibo para la misma clave de envío. No necesita preparación: para un envío de Dorian, los archivos de Atlas se leen y el informe se guarda a través de la ruta de familia de Dorian en local (`POST /family/comparisons/call`, limitada a las referencias y al proyecto de ese envío), así que la app no necesita ser miembro del proyecto de Atlas. `PYGMALION_DORIAN_URL` cambia la dirección de Dorian (la encuentra a través del Hub; por defecto `http://127.0.0.1:8741`).
- **Juez por logits.** Puntúa una rúbrica a partir de las probabilidades de los tokens y compara un modelo base con un adaptador. Indica en `logit.python` un Python con las dependencias del entrenador o usa un servidor que devuelva log-probabilidades.
- **Predictores de sí o no.** `verdict_compare` mide cuantos predictores quieras contra respuestas conocidas: orden, precisión, cobertura, calibración y cifras por etiqueta, con intervalos que remuestrean grupos enteros y la diferencia emparejada con una base.
- **Banco de voz a texto.** La pantalla Voz compara motores de transcripción con audios que incluyen transcripciones de referencia. Calcula la tasa de error por palabra y por carácter, el tiempo hasta el primer texto y el factor de tiempo real. Usa un entorno Python con el reconocedor compatible instalado o configura un motor por comandos. Véase [la guía del banco de voz](docs/evaluation/SPEECHBENCH.md).
- Las evaluaciones de entrenamiento llaman al módulo Evaluación activo dentro del mismo proceso. La evaluación manual está disponible con el interruptor de Evaluaciones automáticas desactivado. Los argumentos de las herramientas están en [docs/evaluation/API.md](docs/evaluation/API.md).

### Pantallas
La pantalla Funciones está en castellano. Entrenamiento y Evaluación tienen castellano por defecto, un selector de inglés, tema oscuro y vistas para ordenador y móvil. Entrenamiento incluye panel, modelos base (con búsqueda y descarga en Hugging Face), datasets, entrenamiento, trabajos, fusión, cuantización, contexto, linaje, captura y ajustes; desde Entrenar se abren el Revisor y el modelo que elige herramientas.

### Límites
- No instala PyTorch ni llama.cpp. Los trabajadores de entrenamiento, fusión y sondeo corren en un entorno Python aparte que preparas tú; la app dice qué falta y el comando para arreglarlo.
- Solo entrena modelos de lenguaje decodificadores desde puntos de control safetensors que el `transformers` instalado pueda cargar; los pesos basados en pickle se rechazan.
- YaRN cambia la configuración, no los pesos; la calidad en el extremo de la ventana hay que medirla con el módulo de Evaluación.
- La evaluación con datos apartados necesita un modelo juez configurado; sin él, la ejecución se rechaza indicando el ajuste que hay que cambiar.
- La evaluación de resultados de entrenamiento requiere el módulo Evaluación activo. Las fuentes de datasets de otras apps usan el Hub y la app seleccionada. Los ejemplos sintéticos necesitan un modelo profesor accesible.
- La estimación de tiempo es una constante de rendimiento aproximada que las mediciones sustituyen mientras corre el trabajo.
- La captura necesita un servidor llama.cpp (`llama-server`) o vLLM al que pueda llegar; en llama.cpp las herramientas solo se renderizan con un servidor arrancado con `--jinja`, y las llamadas que no puede verificar se marcan como no verificadas.

## Cómo ejecutarlo

Requiere Python 3.11 o posterior. Para recompilar las interfaces web se necesita Node 22.13 o posterior.

Windows:

```powershell
git clone https://github.com/Luissalet/PygmalionsHoard.git
cd PygmalionsHoard
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m pygmalion_hoard   # http://127.0.0.1:5202
```

Linux y macOS:

```sh
git clone https://github.com/Luissalet/PygmalionsHoard.git
cd PygmalionsHoard
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m pygmalion_hoard   # http://127.0.0.1:5202
```

`scripts/launch.py`, con el mismo Python, arranca la app o abre en el navegador la que ya está en marcha.

El entorno del entrenador es aparte. Créalo una vez y apunta `env.python` en Ajustes a él:

```bash
python -m venv <trabajo>/venv
<trabajo>/venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
<trabajo>/venv/Scripts/python -m pip install -U transformers peft trl accelerate datasets bitsandbytes safetensors huggingface_hub gguf numpy
```

Para trabajar con GGUF fija `llama.bin_dir` (llama-quantize, llama-imatrix, llama-perplexity, llama-server) y `llama.src_dir` (fuentes de llama.cpp con los scripts de conversión). Ajustes y `env_check` muestran exactamente qué falta.

Las interfaces de Entrenamiento y Evaluación vienen compiladas en `pygmalion_hoard/static` y `galton_hoard/static`. Para recompilar ambas, ejecuta `npm ci` y después `npm run build`. El comando principal escucha en la dirección local y solo abre el navegador si se solicita. Acepta `--port`, `--data-dir` y `--browser`. Si la app ya ocupa el puerto preferido, muestra su dirección y sale. Si el puerto lo ocupa otro programa, busca uno libre salvo con `PORT_STRICT=1`.

Usa `PYGMALION_PORT` (5202 por defecto) y `PYGMALION_DATA_DIR` para cambiar el puerto y la carpeta de datos del estudio. Entrenamiento lee `PYGMALION_SCHEDULER=0` para desactivar sus carriles de trabajos en segundo plano, `PYGMALION_OFFLINE=1` para el modo sin conexión de la descarga de modelos y las integraciones con el Hub, `PYGMALION_WORKERS_DIR` para cambiar la carpeta de procesos de trabajo y `PYGMALION_HTTP_TIMEOUT_S` para el cliente de descarga de modelos. Indica `PYGMALION_HF_TOKEN` en el entorno o guarda el token en Ajustes. La protección HTTP exterior del estudio admite direcciones locales de bucle invertido. `PYGMALION_ALLOWED_HOSTS` se aplica a la factoría aislada de Entrenamiento.

Evaluación tiene sus propias opciones `GALTON_OFFLINE`, `GALTON_SCHEDULER` y `GALTON_HTTP_TIMEOUT_S`. `GALTON_WHISPER_PYTHON` puede indicar al banco de voz qué Python tiene instalado el reconocedor compatible. Para puntuar por logits en local, `PYGMALION_ENV_PYTHON` sirve de alternativa si no hay un Python configurado ni se encuentra en la ubicación predeterminada del entrenador.

La carpeta de datos predeterminada contiene la base de datos de Entrenamiento (`pygmalion.db`), las versiones de datasets, los registros, el token MCP de la app y `secrets.env` para el token de Hugging Face que se guarda en Ajustes y cuyo valor nunca se muestra. `paths.work` permite elegir dónde se guardan los modelos descargados y las salidas de los trabajos. Evaluación usa por defecto la subcarpeta `evaluation/`. El fichero `modules.json` de la carpeta de datos recoge los módulos activos y dónde están sus datos. Para adoptar una carpeta de Evaluación existente en su sitio, ejecuta `python scripts/adopt_evaluation.py --evaluation-data <carpeta>`. Pasa `--data-dir` si usas una carpeta de datos personalizada para el estudio. El script asigna la carpeta y deja todos los módulos desactivados sin copiar ni convertir datos. Véase [docs/FUSION.md](docs/FUSION.md).

## Conexión con Faustus y el Hoard Hub

**Direcciones de familia.** `faustus-plugin.json` declara `x-family.open`, de modo que la paleta y la búsqueda del Hub abren el elemento exacto: un trabajo (`hoard://pygmalion/job/<id>`), un modelo base (`.../model/<id>`), un artefacto producido (`.../artifact/<id>`), un dataset (`.../dataset/<id>`) y una sesión de captura (`.../capture/<id>`) se abren en `/training/`, y el trabajo del módulo Evaluación alojado se abre en `/evaluation/` (`hoard://galton/run/<id>`, `suite`, `matrix`, `brief-run`, `web-run`, `video-run`, `agent-campaign`).

- `faustus-plugin.json` es el manifiesto. Ejecuta `python mcp_server.py` para usar el puente MCP por stdio `pygmalion-hoard`. Enumera el catálogo estático sin abrir bases de datos ni arrancar módulos. Envía las llamadas a la app en marcha con su token MCP. El puente busca `mcp-token` en la carpeta de datos configurada. Con la carpeta predeterminada, la ruta es `data/mcp-token`. Usa `PYGMALION_URL` si la dirección local es distinta y ajusta `PYGMALION_DATA_DIR` a la carpeta de datos de la app o indica un fichero de token aparte mediante `PYGMALION_TOKEN_FILE`.
- Las herramientas de Entrenamiento que aceptan `wait_s` esperan hasta 150 segundos. Cada herramienta de Evaluación indica su límite en el esquema de argumentos. Las herramientas de borrado de Entrenamiento requieren `confirm=true`. Permitir una GPU reservada al propietario requiere `confirm_reserved=true` y su permiso.
- Un botón «Faustus» abre el panel de asistente común de la familia, con el modelo base, dataset, trabajo o artefacto en pantalla y los campos de entrenamiento sin guardar; las listas se refrescan tras cada turno.
- Los arrendamientos de GPU y el servicio de modelo global configurado vienen del hub. La app lleva skills para agentes conectados (`model-finetune-and-eval`, `eval-harness`, `prompt-optimizer`, `measured-improvement`, `cross-model-review`).
- Los detalles abiertos desde una dirección de familia muestran **Relacionado en la familia**. Los informes de evaluación guardados en un proyecto de la familia se guardan en Atlas con un enlace de vuelta a la ejecución.
- El bloque `x-knowledge` del manifiesto dice a la memoria central de la familia qué sabe esta app: escribe `dataset` (fichas de versión publicadas), emite `pygmalion.job.done`, `galton.job.done` y `galton.agentbench.finished`, y su catálogo puede leer las tablas `artifacts`, `dataset_versions`, `datasets` y `jobs` sin sus columnas de texto libre ni de rutas (ver docs/KNOWLEDGE.md del Hub).

Herramientas de entrenamiento (67): `pygmalion_overview`, `env_check`, `bases_list`, `base_get`, `hf_search`, `base_download`, `datasets_list`, `dataset_get`, `dataset_export`, `dataset_memory_search`, `dataset_publish`, `dataset_build_suite`, `dataset_create`, `dataset_from_file`, `dataset_records`, `dataset_review`, `dataset_preview_source`, `dataset_apply`, `dataset_delete`, `train_plan`, `train_start`, `router_view`, `router_train`, `router_use`, `reviews_view`, `reviews_build`, `reviews_train`, `reviews_score`, `reviews_report`, `reviews_serve`, `reviews_predict`, `reviews_forget`, `merge_check`, `merge_lora_start`, `merge_models_start`, `ctx_extend_start`, `ctx_fit`, `convert_start`, `quantize_start`, `perplexity_start`, `jobs_list`, `job_get`, `job_cancel`, `job_finish`, `job_resume`, `job_delete`, `artifacts_list`, `artifact_get`, `artifact_recipe`, `artifact_update`, `artifact_delete`, `lineage_graph`, `evaluate_plan`, `evaluate_start`, `publish_ollama`, `publish_llama`, `unpublish`, `settings_get`, `settings_set`, `secret_set`, `gpu_status`, `capture_proxy`, `capture_sessions`, `capture_session`, `capture_outcome`, `capture_export`, `capture_delete`. Argumentos en [docs/API.md](docs/API.md).


Los controles de módulo son `pygmalion_modules` y `pygmalion_set_module` para `training`, `evaluation` y `automation`. Las herramientas de Evaluación con nombres que coinciden usan `evaluation_settings_get`, `evaluation_settings_set` y `evaluation_gpu_status` en el catálogo combinado.

La API HTTP local expone `GET /api/health`, `GET /api/modules`, `PUT /api/modules/{key}` con `{"enabled": true}` o `{"enabled": false}`, y `POST /api/modules/stop-all`. Consulta el catálogo combinado con `GET /api/agent/tools` y llama a una herramienta con `POST /api/agent/call`, un token de la app como Bearer y `{"name": "<herramienta>", "arguments": {}}`. Una llamada a una herramienta de un módulo desactivado devuelve HTTP 409.

<details>
<summary>Herramientas de evaluación (152)</summary>

`galton_overview`, `galton_status`, `models_list`, `models_refresh`, `model_get`, `model_add`, `model_update`, `model_remove`, `suites_list`, `suite_get`, `case_get`, `suite_create`, `suite_update`, `suite_duplicate`, `suite_remove`, `case_add`, `case_update`, `case_remove`, `cases_import`, `benchmark_import`, `case_try`, `escalation_start`, `escalation_get`, `checkers_list`, `answer_check`, `run_plan`, `run_start`, `run_status`, `run_cancel`, `run_discard`, `run_restore`, `run_resume`, `runs_list`, `run_results`, `run_results_export`, `run_report_targets`, `run_report_save`, `run_regression_suite`, `galton_run`, `measure_new`, `judge_run`, `leaderboard`, `compare`, `gates_correlation`, `recommend`, `routes_get`, `routes_publish`, `arena_next`, `arena_vote`, `arena_ratings`, `settings_get`, `settings_set`, `gpu_status`, `notices_list`, `housekeeping_run`, `rulebench_tasks`, `rulebench_score`, `harness_catalog`, `harness_matrix_start`, `harness_matrix_status`, `harness_matrix_result`, `harness_cell`, `harness_matrix_cancel`, `harness_matrix_list`, `langbench_task`, `langbench_judge`, `videobench_catalog`, `videobench_prompt`, `videobench_start`, `videobench_status`, `videobench_result`, `videobench_item`, `videobench_cancel`, `videobench_list`, `briefbench_catalog`, `briefbench_brief`, `briefbench_start`, `briefbench_status`, `briefbench_result`, `briefbench_item`, `briefbench_cancel`, `briefbench_list`, `briefbench_delete`, `webrebuild_catalog`, `webrebuild_site`, `webrebuild_start`, `webrebuild_status`, `webrebuild_result`, `webrebuild_item`, `webrebuild_code`, `webrebuild_cancel`, `webrebuild_list`, `webrebuild_delete`, `webrebuild_score`, `webrebuild_websitebench`, `speechbench_engines`, `speechbench_corpus`, `speechbench_start`, `speechbench_result`, `speechbench_list`, `speechbench_cancel`, `logit_judge_run`, `logit_judge_result`, `logit_judge_list`, `logit_judge_probe`, `logit_judge_cancel`, `logit_judge_delete`, `verdict_compare`, `verdict_result`, `verdict_list`, `verdict_delete`, `agentbench_catalog`, `agentbench_start`, `agentbench_status`, `agentbench_result`, `agentbench_cell`, `agentbench_trial`, `agentbench_sync`, `agentbench_cancel`, `agentbench_list`, `tournament_table`, `tournament_duel`, `tournament_export`, `tournament_note`, `tournament_note_remove`, `pygmalion_suit_eval_define`, `pygmalion_suit_library`, `pygmalion_suit_eval_list`, `pygmalion_suit_eval_get`, `pygmalion_suit_eval_record`, `pygmalion_suit_eval_check`, `pygmalion_suit_eval_score`, `pygmalion_suit_eval_export`, `pygmalion_suit_eval_delete`, `rag_sets`, `rag_set_save`, `rag_set_get`, `rag_set_delete`, `rag_cases_generate`, `rag_case_save`, `rag_cases_review`, `rag_case_remove`, `rag_probe`, `rag_run_start`, `rag_run_status`, `rag_run_result`, `rag_run_list`, `rag_run_cancel`, `rag_run_delete`, `rag_compare`, `evaluate_procedure_pair`, `family_delivery_get`

</details>

## Estructura del proyecto

| Ruta | Contenido |
| --- | --- |
| `pygmalion_hoard/` | Paquete Python: API, entrenamiento, trabajos, linaje, captura, interfaz estática |
| `galton_hoard/` | Módulo de evaluación |
| `client/`, `evaluation-client/` | Interfaces de entrenamiento y evaluación |
| `mcp_server.py` | Puente MCP por stdio |
| `faustus-plugin.json` | Manifiesto del plugin de Faustus |
| `compatibility/` | Manifiestos de compatibilidad de antiguas identidades de app |
| `scripts/` | Lanzador, generador de la documentación de la API, ayudante de adopción |
| `docs/` | Referencias de arquitectura, fusión y API |
| `provenance/` | Inventario de orígenes |
| `tests/`, `evaluation_tests/`, `fusion_tests/` | Pruebas |

## Desarrollo

```bash
python -m pytest tests evaluation_tests fusion_tests --import-mode=importlib
python scripts/gen_api_doc.py --check                        # comprueba la referencia de la API de Entrenamiento
python scripts/evaluation/gen_api_doc.py --check             # comprueba la referencia de la API de Evaluación
npm run build                                              # recompila ambas interfaces web
```

Para regenerar la referencia de la API de Entrenamiento en `docs/API.md`, ejecuta `python scripts/gen_api_doc.py`.

FastAPI, SQLite (WAL) y un gestor de trabajos de dos carriles; React 19, Vite y Tailwind para la interfaz. Véanse [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) y [AGENTS.md](AGENTS.md). Licencia: MIT.

La sonda de solo lectura `pygmalion_link_health` admite una llamada HTTP autenticada sin argumentos y devuelve el ID y el estado de la app sin abrir conjuntos de datos ni activar los motores de entrenamiento y evaluación.
