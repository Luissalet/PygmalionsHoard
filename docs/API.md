# Pygmalion's Hoard - agent tools

Every tool is served by the app at `GET /api/agent/tools` and `POST /api/agent/call` (Bearer token from `data/mcp-token`), by the stdio bridge `mcp_server.py`, and to the bundled UI through `POST /api/ui/call`. The argument tables are generated from the code (`python scripts/gen_api_doc.py`).

## `pygmalion_overview`

Studio at a glance: environment, GPUs, running jobs, latest artifacts. Resumen de Pygmalion.

Start here. Lists what is missing and the next sensible step.
Sinónimos: qué puedo hacer, estado del estudio, trabajos en marcha, modelos, entrenamientos

Annotations: readOnlyHint, idempotentHint.

## `env_check`

Check the trainer environment, llama.cpp tools and Ollama and how to fix gaps. Comprobar entorno.

Runs the probe in the trainer's Python: versions, CUDA, bitsandbytes, free disk; finds llama-quantize, llama-imatrix and the convert scripts.
Sinónimos: instalar, falta torch, CUDA, bitsandbytes, llama.cpp, configuración, diagnóstico

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `fresh` (boolean) | no | Run the probe again (a few seconds) instead of answering from the last check. |

## `bases_list`

Base models on disk with size, architecture, trainable and convertible badges. Modelos base locales.

Sinónimos: qué modelos tengo, carpetas hf, bases, descargados

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `deep` (boolean) | no | Also ask the trainer environment which architectures transformers can load (slower). |

## `base_get`

One base model: config, memory estimate, support check, derived artifacts. Detalle de un modelo base.

Sinónimos: arquitectura, contexto, parámetros, ¿se puede entrenar?, ¿se puede convertir?

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `base` (string) | yes | Base model artifact id, name or folder path. |

## `hf_search`

Search Hugging Face for base models by text, with size, licence and gating. Buscar modelos en Hugging Face.

Network use. Sorted by downloads by default.
Sinónimos: buscar modelo, descargar qwen, llama, gemma, más descargados

Annotations: readOnlyHint, idempotentHint, openWorldHint.

| Argument | Required | Description |
|---|---|---|
| `query` (string) | yes | Text to search, e.g. 'qwen 4b instruct'. |
| `pipeline` (text-generation \| image-text-to-text) | no |  |
| `sort` (downloads \| likes \| lastModified \| trendingScore) | no |  |
| `limit` (integer) | no |  |

## `base_download`

Download a base model from Hugging Face into the work folder (confirm=true after the size). Descargar modelo.

Without confirm it only reports the download size and the free disk. Resumable. Only safetensors, configs and tokenizer files.
Sinónimos: bajar modelo, traer de Hugging Face, descarga

Annotations: idempotentHint, openWorldHint.

| Argument | Required | Description |
|---|---|---|
| `repo_id` (string) | yes | Hugging Face repository, e.g. 'Qwen/Qwen3-4B'. |
| `revision` (string) | no |  |
| `confirm` (boolean) | no | Without it the call only reports the download size. Repeat with true after showing it. |

## `datasets_list`

List datasets with their versions, record counts and tokens. Lista de datasets.

Sinónimos: mis datos, conjuntos de entrenamiento, corpus

Annotations: readOnlyHint, idempotentHint.

## `dataset_get`

One dataset with its versions, stats, recipe and split. Detalle de un dataset.

Sinónimos: histograma de longitudes, balance de roles, versiones, receta, PII

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes | Dataset id or name (or a version id). |
| `n` (integer/null) | no | Version number; the latest when omitted. |
| `include_dataset` (boolean) | no | Include the parent dataset when looking up a version by id. |

## `dataset_export`

Export one dataset partition to JSONL. Descargar la partición de un dataset.

Exports usable records without bookkeeping. For large partitions paginate with offset and limit.
Sinónimos: descargar entrenamiento, descargar evaluación, exportar, jsonl

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes | Dataset id or name (or a version id). |
| `n` (integer/null) | no | Version number; the latest when omitted. |
| `split` (train \| eval) | yes | Partition to export. |
| `offset` (integer) | no | Partition offset for paged reads. |
| `limit` (integer/null) | no | Records to export. The UI can request the complete partition. |

## `dataset_memory_search`

Find central memory excerpts for a dataset. Buscar extractos en la memoria central.

Returns excerpts with their original addresses, suitable for dataset_create sources.
Sinónimos: buscar en la familia, extractos, referencias

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `query` (string) | yes | Words to look for in central memory. |
| `scope` (object/null) | no | Optional central memory scope. |
| `limit` (integer) | no | Number of excerpts to return. |

## `dataset_publish`

Publish a dataset version card to memory. Publicar una ficha en la memoria central.

Publishes aggregate metadata under the version URI. Never sends the dataset rows.
Sinónimos: memoria central, compartir ficha, publicar versión

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes | Dataset id or name (or a version id). |
| `n` (integer/null) | no | Version number; the latest when omitted. |
| `scope` (object/null) | no | Optional destination scope in central memory. |

## `dataset_build_suite`

Create a suite from a held-out dataset split. Crear suite desde el conjunto de datos.

Requires Evaluation. Builds or reuses the suite for this version without launching a model.
Sinónimos: apartados, partición de evaluación, crear prueba

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes | Dataset id or name (or a version id). |
| `n` (integer/null) | no | Version number; the latest when omitted. |

## `dataset_create`

Build a dataset version from files, folders, JSONL/CSV, family apps or a teacher model. Crear dataset.

Sources combine in one build; operations (dedupe, length, language, PII) run in order; the split is seeded. Immutable versions.
Sinónimos: preparar datos, juntar textos, destilar, sintético, importar JSONL, usar mis escritos

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `name` (string) | no | Name of a new dataset (letters, digits, spaces, dots and hyphens). |
| `dataset` (string) | no | Add a new version to this existing dataset instead of creating one. |
| `description` (string) | no |  |
| `kind` (string/null) | no | Force the record kind; detected from the sources when omitted. |
| `sources` (array) | yes | Sources to combine. Each has a `type`: jsonl {text\|path}, csv {text\|path, columns:{prompt,response,text}}, files {paths}, folder {path, extensions}, family {app, tool, arguments, items_path, mapping:{prompt,response,text}}, synthetic {task, from:[sources], max_items, per_chunk}. |
| `operations` (array) | no | Operations in order: {op:'dedupe_exact'}, {op:'dedupe_near', threshold}, {op:'length', min_chars, max_chars}, {op:'language', keep:['es','en']}, {op:'pii', mode:'mask'\|'drop'}. |
| `split` (object) | no | {eval_pct, min_eval, seed}; defaults 5 %, 20 records, seed 42. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `dataset_from_file`

Turn one file into a dataset, with no settings to choose. Crear un dataset con un archivo.

A table is read by its column names (prompt and response, question and answer, or text); a text is cut into passages.
Sinónimos: importar una tabla, tarjetas, preguntas y respuestas, un texto mío

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `path` (string) | yes | Absolute path of the file: csv, tsv, jsonl, json, txt or md. |
| `title` (string) | no | Name for the dataset; the file's own when omitted. A taken name gets a number. |

## `dataset_records`

Page through a dataset version's records with filters. Registros de un dataset.

Sinónimos: ver ejemplos, filtrar por estado, buscar en el dataset, sintéticos pendientes

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes |  |
| `n` (integer/null) | no |  |
| `offset` (integer) | no |  |
| `limit` (integer) | no |  |
| `status` ( \| ok \| pending \| rejected) | no |  |
| `text` (string) | no |  |
| `source` (string) | no |  |
| `synthetic` (boolean/null) | no |  |
| `split` ( \| train \| eval \| none) | no |  |
| `lang` ( \| es \| en) | no |  |
| `min_chars` (integer) | no |  |
| `max_chars` (integer) | no |  |
| `has_pii` (boolean/null) | no |  |

## `dataset_review`

Accept, reject or edit records; the result is a new version. Revisar dataset.

Sinónimos: aceptar, rechazar, corregir ejemplos, aprobar sintéticos

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes |  |
| `n` (integer/null) | no |  |
| `accept` (array) | no | Record indexes to accept. |
| `reject` (array) | no | Record indexes to reject. |
| `edit` (object) | no | Index to the corrected record, in the dataset's own format. |
| `accept_all_pending` (boolean) | no | Accept every pending (synthetic) record. |

## `dataset_preview_source`

Show what a source would yield (first items, kind, notes) without building. Vista previa de una fuente.

For a family app it shows what the tool returned; for a synthetic source it estimates time and cost.
Sinónimos: probar fuente, qué sale de esta carpeta, qué devuelve la app

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `source` (object) | yes | One source as in dataset_create. A synthetic source only estimates unless sample=true. |
| `limit` (integer) | no |  |

## `dataset_apply`

Apply operations (dedupe, length, language, PII) to a version; makes a new version. Limpiar dataset.

Sinónimos: deduplicar, filtrar por longitud, enmascarar datos personales, idioma

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes |  |
| `n` (integer/null) | no |  |
| `operations` (array) | yes |  |

## `dataset_delete`

Delete a dataset and its versions (confirm=true). Borrar dataset.

Artifacts trained on it keep their lineage.
Sinónimos: eliminar datos

Annotations: destructiveHint.

| Argument | Required | Description |
|---|---|---|
| `dataset` (string) | yes |  |
| `confirm` (boolean) | no |  |

## `train_plan`

Plan a LoRA/QLoRA run: parameters, memory and time estimate, GPU that fits. Plan de entrenamiento.

The estimate shows its formula. Call before train_start.
Sinónimos: cuánta VRAM, cuánto tarda, qué rango, qué learning rate, cabe en la GPU

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `method` (string/null) | no |  |
| `rank` (integer/null) | no |  |
| `alpha` (integer/null) | no |  |
| `dropout` (number/null) | no |  |
| `lr` (number/null) | no |  |
| `seq_len` (integer/null) | no |  |
| `batch` (integer/null) | no |  |
| `grad_accum` (integer/null) | no |  |
| `epochs` (number/null) | no |  |
| `max_steps` (integer/null) | no |  |
| `warmup` (number/null) | no |  |
| `weight_decay` (number/null) | no |  |
| `eval_every` (integer/null) | no |  |
| `save_every` (integer/null) | no |  |
| `seed` (integer/null) | no |  |
| `target_modules` (array/null) | no | Last names of the layers to adapt (q_proj, v_proj...) or ['all']. |
| `train_on` (string/null) | no |  |
| `gradient_checkpointing` (boolean/null) | no |  |
| `loss_by` (string/null) | no | token: every labelled token counts the same; example: every record counts the same (times its weight), for short answers. |
| `answer_share` (number/null) | no | With loss_by=example: share of the loss on the first token of the answer. |
| `choices` (array/null) | no | Two one-token answers, e.g. ['A','B']: evaluations also measure how well B is ranked (area under the ROC curve). |
| `keep_best` (boolean/null) | no | Keep the adapter of the best evaluation instead of the last one. |
| `eval_max_examples` (integer/null) | no | Most evaluation records used in each evaluation (200 by default). |
| `base` (string) | yes | Base model artifact id, name or folder path. |
| `dataset` (string) | yes | Dataset id or name (or a version id). |
| `dataset_n` (integer/null) | no | Dataset version number; the latest when omitted. |

## `train_start`

Start a LoRA/QLoRA fine-tune (optionally the full recipe after it). Entrenar un modelo.

Queues a pipeline: train, then the steps in `after` (merge, convert, quantize, publish, evaluate). Waits for an allowed GPU lease.
Sinónimos: ajustar, afinar, fine-tune, LoRA, QLoRA, enseñar mi estilo, receta completa

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `method` (string/null) | no |  |
| `rank` (integer/null) | no |  |
| `alpha` (integer/null) | no |  |
| `dropout` (number/null) | no |  |
| `lr` (number/null) | no |  |
| `seq_len` (integer/null) | no |  |
| `batch` (integer/null) | no |  |
| `grad_accum` (integer/null) | no |  |
| `epochs` (number/null) | no |  |
| `max_steps` (integer/null) | no |  |
| `warmup` (number/null) | no |  |
| `weight_decay` (number/null) | no |  |
| `eval_every` (integer/null) | no |  |
| `save_every` (integer/null) | no |  |
| `seed` (integer/null) | no |  |
| `target_modules` (array/null) | no | Last names of the layers to adapt (q_proj, v_proj...) or ['all']. |
| `train_on` (string/null) | no |  |
| `gradient_checkpointing` (boolean/null) | no |  |
| `loss_by` (string/null) | no | token: every labelled token counts the same; example: every record counts the same (times its weight), for short answers. |
| `answer_share` (number/null) | no | With loss_by=example: share of the loss on the first token of the answer. |
| `choices` (array/null) | no | Two one-token answers, e.g. ['A','B']: evaluations also measure how well B is ranked (area under the ROC curve). |
| `keep_best` (boolean/null) | no | Keep the adapter of the best evaluation instead of the last one. |
| `eval_max_examples` (integer/null) | no | Most evaluation records used in each evaluation (200 by default). |
| `base` (string) | yes | Base model artifact id, name or folder path. |
| `dataset` (string) | yes | Dataset id or name (or a version id). |
| `dataset_n` (integer/null) | no | Dataset version number; the latest when omitted. |
| `name` (string) | no | Name for the adapter. |
| `after` (object/null) | no | Steps after the training: {merge: true, convert: 'f16'\|'bf16'\|'q8_0', quantize: ['Q4_K_M'], imatrix: true, calibration: {source:'bundled'\|'dataset', dataset}, perplexity: true, publish: {target:'ollama'\|'llama'\|'both', name, tag, num_ctx}, evaluate: {intent:'dataset'\|'style'\|'code'\|'context'\|'general', suites:[...], against: artifact, regression}}. |
| `force` (boolean) | no | Queue it even when the estimate does not fit the allowed GPUs. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `router_view`

The model that chooses the assistant's tools, and its trainings. Ver el modelo que elige herramientas.

Which one is in use, what each training learned from and its figures before and after; how many tools it knows and how many solved requests there are to learn from.
Sinónimos: enrutador, qué herramienta usar, selección de herramientas, aciertos, entrenamientos

Annotations: readOnlyHint, idempotentHint.

## `router_train`

Teach the model that chooses the assistant's tools again. Reentrenar el que elige herramientas.

Starts from the model in use, learns what was asked since, measures both on the newest requests, which it does not learn from, and puts the new one in place if it is better (use).
Sinónimos: enrutador, aprender de mis encargos, mejorar la elección de herramientas, herramientas nuevas

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `use` (boolean) | no | Put the new model in place when it does better with the requests kept apart. The one there was can always come back. |
| `write` (integer) | no | Most tools without any request for which the teacher model writes some first (0: none; skipped without a teacher). |
| `epochs` (integer) | no | Passes over everything; 0 chooses: 2 from the model in use, 6 from the public base. |
| `lr` (number) | no | Learning rate; 0 chooses. |
| `batch` (integer) | no |  |
| `device` (auto \| cpu) | no | cpu: without a GPU (hours instead of minutes). |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `router_use`

Change the model that chooses the assistant's tools, or go back. Cambiar el modelo que elige herramientas.

The assistant notices within a minute and keeps answering meanwhile.
Sinónimos: enrutador, volver al anterior, usar este modelo

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `training` (string) | yes | Name of a training of router_view, or 'before' for the model that was in place before the first change. |

## `reviews_view`

The reviewer: its experiment, what each system said and the table. Ver el revisor.

A reviewer learned from the reviews of the family's board: which delivery will come back with changes. Also lists deliveries by score or shows one in full.
Sinónimos: revisor pequeño, entregas, veredictos, Ágora, aciertos, quién contesta

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `experiment` (string) | no | Experiment name; the newest when empty. |
| `case` (string) | no | A delivery id (task and revision, e.g. '512r2'): its text, its answer and what every system said. |
| `system` (string) | no | List the deliveries sorted by what this system said. |
| `part` (test \| valid \| train) | no |  |
| `only` ( \| changes \| approved) | no | Only the deliveries that ended this way. |
| `cases` (boolean) | no | List deliveries even without a system. |
| `detail` (boolean) | no | Add the figures per repository and the calibration of every system to the table (long). |
| `offset` (integer) | no |  |
| `limit` (integer) | no |  |

## `reviews_build`

Read the board's reviewed deliveries and cut them by date. Preparar los datos del revisor.

Each delivery with its changes and its verdict; the review itself and anything dated after the delivery stay out of what a model reads. Oldest to learn, newest to measure, and no task in two parts.
Sinónimos: extraer entregas, revisiones, dataset del Ágora, experimento

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `name` (string) | no |  |
| `board` (string) | no | Path of the board's database; the setting reviews.board when empty. Opened read-only. |
| `repos` (array) | no | Repositories the deliveries cite, or folders of repositories; the setting reviews.repos when empty. |
| `diffs` (array) | no | Caches of changes already read on another computer (diffs.jsonl.gz). |
| `valid` (number) | no | Share of the deliveries, before the test part, used to choose settings. |
| `test` (number) | no | Share of the deliveries, the newest, measured once. |
| `chars` (integer) | no | Most characters of a delivery a model reads. |
| `skip_spaces` (array) | no | Spaces of the board to leave out. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `reviews_train`

Teach a base model to foresee what the review will say, and why. Entrenar el revisor.

Builds the dataset of the experiment and starts a LoRA run with the settings of a one-letter answer; any training parameter can be changed.
Sinónimos: ajuste fino del revisor, LoRA, clasificación, motivos

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `method` (string/null) | no |  |
| `rank` (integer/null) | no |  |
| `alpha` (integer/null) | no |  |
| `dropout` (number/null) | no |  |
| `lr` (number/null) | no |  |
| `seq_len` (integer/null) | no |  |
| `batch` (integer/null) | no |  |
| `grad_accum` (integer/null) | no |  |
| `epochs` (number/null) | no |  |
| `max_steps` (integer/null) | no |  |
| `warmup` (number/null) | no |  |
| `weight_decay` (number/null) | no |  |
| `eval_every` (integer/null) | no |  |
| `save_every` (integer/null) | no |  |
| `seed` (integer/null) | no |  |
| `target_modules` (array/null) | no | Last names of the layers to adapt (q_proj, v_proj...) or ['all']. |
| `train_on` (string/null) | no |  |
| `gradient_checkpointing` (boolean/null) | no |  |
| `loss_by` (string/null) | no | token: every labelled token counts the same; example: every record counts the same (times its weight), for short answers. |
| `answer_share` (number/null) | no | With loss_by=example: share of the loss on the first token of the answer. |
| `choices` (array/null) | no | Two one-token answers, e.g. ['A','B']: evaluations also measure how well B is ranked (area under the ROC curve). |
| `keep_best` (boolean/null) | no | Keep the adapter of the best evaluation instead of the last one. |
| `eval_max_examples` (integer/null) | no | Most evaluation records used in each evaluation (200 by default). |
| `base` (string) | yes | Base model to teach. |
| `experiment` (string) | no |  |
| `name` (string) | no |  |
| `everything` (boolean) | no | Teach the validation part too, once the settings are chosen (no evaluation during the run). |
| `with_reasons` (boolean) | no | Also teach the reason after the answer. |
| `history` (boolean) | no | Put before each delivery how often its author, reviewer and repository ended in changes until then. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `reviews_score`

Ask a system about the deliveries it has not seen: simple models, a model, a server. Puntuar entregas.

Keeps the probability of changes it gives to each one. sample asks about a fixed subset (for a large model).
Sinónimos: línea base, regresión logística, embeddings, adaptador, modelo grande, mezcla

Annotations: idempotentHint, openWorldHint.

| Argument | Required | Description |
|---|---|---|
| `what` (simple \| model \| server \| blend) | yes | simple: the models a trained one has to beat; model: a base or an adapter; server: any server with log-probabilities; blend: several of the measured ones as one. |
| `experiment` (string) | no |  |
| `model` (string) | no | model: artifact id or name of the adapter or base. |
| `with_base` (boolean) | no | model: also ask the base without its adapter. |
| `server` (object/null) | no | server: {url, model, mode, parallel, max_tokens}. mode 'letters' (default) reads the probability of each answer; 'number' lets the model think and write its estimate. |
| `embedding` (string) | no | simple: an embedding model, to measure the text as a vector too. |
| `systems` (array) | no | blend: names of the systems. |
| `sample` (integer) | no | Ask only about this many test deliveries, always the same ones; 0 = all. |
| `history` (boolean) | no | Give the model the record of author, reviewer and repository too. An adapter is always asked the way it was taught. |
| `name` (string) | no | Name in the table. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `reviews_report`

Compare the systems with intervals, calibration and figures per repository. Comparar revisores.

Measured by the evaluation module on the test part, with the threshold chosen on validation; says whether each one clearly beats the baseline.
Sinónimos: acierto, precisión, cobertura, calibración, por repositorio, supera a la base

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `experiment` (string) | no |  |
| `systems` (array) | no | Compare only these, on the deliveries they all answered. Without a list the table is kept. |
| `baseline` (string) | no | System the others are compared with; the one of the numbers when empty. |
| `precision` (number/null) | no | Choose the threshold on validation to reach this precision; best F1 when empty. |
| `detail` (boolean) | no | Add the figures per repository and the calibration of every system (long). |

## `reviews_serve`

Choose which system answers about new deliveries, or turn it off. Poner a trabajar el revisor.

The hub asks it when a delivery arrives and leaves a note in the thread; it never blocks nor replaces the verdict.
Sinónimos: encender, apagar, avisos de probable cambio, Hub

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `system` (string) | no | System of the last comparison that will answer. Empty with enabled=false: only turn it off. |
| `experiment` (string) | no |  |
| `enabled` (boolean) | no |  |

## `reviews_predict`

How likely a delivery is to come back with changes, and why. Prever la revisión de una entrega.

Sinónimos: probable cambio, riesgo, antes de revisar, entrega nueva

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `task` (integer) | yes | Task of the board. |
| `revision` (integer) | no | Submission revision; the latest when 0. |

## `reviews_forget`

Delete what one system said (confirm=true). Quitar un sistema de la tabla.

Sinónimos: borrar puntuaciones, limpiar experimento

Annotations: destructiveHint.

| Argument | Required | Description |
|---|---|---|
| `system` (string) | yes |  |
| `experiment` (string) | no |  |
| `confirm` (boolean) | no |  |

## `merge_check`

Check that models can be merged (same tensors, shapes, dtypes) before merging. Comprobar fusión.

Sinónimos: compatibles, misma arquitectura, formas distintas

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `models` (array) | yes | Model artifact ids, names or folder paths. |
| `base` (string) | no |  |

## `merge_lora_start`

Fold a LoRA adapter into its base model (optionally the steps after it). Fusionar LoRA con la base.

Sinónimos: mezclar adapter, merge_and_unload, aplicar LoRA

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `base` (string) | yes |  |
| `adapter` (string) | yes | Adapter artifact id or name. |
| `name` (string) | no |  |
| `device` ( \| cpu \| cuda) | no | Where to merge; the setting merge.device when empty (cpu needs no VRAM). |
| `after` (object/null) | no | Steps after the training: {merge: true, convert: 'f16'\|'bf16'\|'q8_0', quantize: ['Q4_K_M'], imatrix: true, calibration: {source:'bundled'\|'dataset', dataset}, perplexity: true, publish: {target:'ollama'\|'llama'\|'both', name, tag, num_ctx}, evaluate: {intent:'dataset'\|'style'\|'code'\|'context'\|'general', suites:[...], against: artifact, regression}}. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `merge_models_start`

Merge models of the same architecture: linear, slerp, ties or dare. Fusionar modelos.

Streams tensor by tensor over safetensors shards; never loads a whole model.
Sinónimos: mezclar modelos, model soup, slerp, TIES, DARE, promedio de pesos

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `models` (array) | yes |  |
| `method` (linear \| slerp \| ties \| dare) | no |  |
| `weights` (array/null) | no | One weight per model (linear, ties, dare). |
| `base` (string) | no | Required by ties and dare: the model the others were tuned from. |
| `t` (number) | no | slerp: interpolation between the first and the second model. |
| `t_map` (object) | no | slerp: {regex on tensor name: t} overrides. |
| `density` (number) | no | ties and dare: fraction of each task vector kept. |
| `lam` (number) | no | ties: scale of the merged task vector. |
| `seed` (integer) | no |  |
| `consensus` (linear \| ties) | no |  |
| `normalize` (boolean) | no |  |
| `name` (string) | no |  |
| `after` (object/null) | no | Steps after the training: {merge: true, convert: 'f16'\|'bf16'\|'q8_0', quantize: ['Q4_K_M'], imatrix: true, calibration: {source:'bundled'\|'dataset', dataset}, perplexity: true, publish: {target:'ollama'\|'llama'\|'both', name, tag, num_ctx}, evaluate: {intent:'dataset'\|'style'\|'code'\|'context'\|'general', suites:[...], against: artifact, regression}}. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `ctx_extend_start`

Make a copy of a model with YaRN rope scaling for a longer context. Ampliar el contexto.

No weights change; quality at the far end must be measured (evaluate with intent=context).
Sinónimos: contexto largo, YaRN, 32k, 128k, ventana de contexto

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `model` (string) | yes |  |
| `factor` (number/null) | no | YaRN factor: 2, 4 or 8. |
| `target_length` (integer/null) | no | Alternative to factor: the context length wanted. |
| `name` (string) | no |  |
| `after` (object/null) | no | Steps after the training: {merge: true, convert: 'f16'\|'bf16'\|'q8_0', quantize: ['Q4_K_M'], imatrix: true, calibration: {source:'bundled'\|'dataset', dataset}, perplexity: true, publish: {target:'ollama'\|'llama'\|'both', name, tag, num_ctx}, evaluate: {intent:'dataset'\|'style'\|'code'\|'context'\|'general', suites:[...], against: artifact, regression}}. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `ctx_fit`

KV-cache memory per context length for a GGUF and whether it fits the allowed GPUs. Tabla de contexto.

Sinónimos: cuánto contexto cabe, memoria KV, caché, longitud máxima

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `gguf` (string) | yes |  |
| `contexts` (array/null) | no | Context lengths to tabulate. |
| `gpu` (integer/null) | no | Only this allowed GPU. |

## `convert_start`

Convert a Hugging Face model (or a LoRA adapter) to GGUF. Convertir a GGUF.

Checks that the installed llama.cpp knows the architecture.
Sinónimos: pasar a GGUF, f16, bf16, convert_hf_to_gguf, adapter GGUF

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `model` (string) | no | Hugging Face model artifact to convert. |
| `adapter` (string) | no | Convert a LoRA adapter to a GGUF adapter instead (needs its base). |
| `base` (string) | no |  |
| `outtype` (f16 \| bf16 \| q8_0) | no |  |
| `name` (string) | no |  |
| `after` (object/null) | no | Steps after the training: {merge: true, convert: 'f16'\|'bf16'\|'q8_0', quantize: ['Q4_K_M'], imatrix: true, calibration: {source:'bundled'\|'dataset', dataset}, perplexity: true, publish: {target:'ollama'\|'llama'\|'both', name, tag, num_ctx}, evaluate: {intent:'dataset'\|'style'\|'code'\|'context'\|'general', suites:[...], against: artifact, regression}}. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `quantize_start`

Quantize a GGUF (several types at once) with an importance matrix from your own text. Cuantizar.

Types: Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M, IQ3_M. The matrix runs on a leased allowed GPU; IQ types are poor without it.
Sinónimos: comprimir, Q4_K_M, imatrix, matriz de importancia, calibración, reducir tamaño

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `gguf` (string) | no | An f16, bf16 or q8_0 GGUF artifact. |
| `model` (string) | no | Alternatively a Hugging Face model: it is converted first. |
| `types` (array) | no | Any of Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M, IQ3_M. |
| `imatrix` (boolean) | no | Compute an importance matrix first (needs a GPU lease); IQ types are poor without it. |
| `calibration` (object/null) | no | {source:'bundled'} or {source:'dataset', dataset, n}: the text the matrix is computed on. |
| `chunks` (integer/null) | no |  |
| `perplexity` (boolean) | no | Measure perplexity of the first type afterwards. |
| `outtype` (f16 \| bf16 \| q8_0) | no |  |
| `name` (string) | no |  |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `perplexity_start`

Measure the perplexity (PPL ± error) of a GGUF on a text. Medir perplejidad.

Sinónimos: PPL, calidad tras cuantizar, comparar cuantizaciones

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `gguf` (string) | yes |  |
| `text` (object/null) | no | {source:'bundled'} or {source:'dataset', dataset, n}. |
| `ctx` (integer/null) | no |  |
| `chunks` (integer/null) | no |  |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `jobs_list`

Queue and history of jobs with state, progress and ETA. Lista de trabajos.

Sinónimos: cola, qué está corriendo, historial, fallidos, interrumpidos

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `states` (array/null) | no | Any of queued, waiting_gpu, running, done, failed, cancelled, interrupted. |
| `kind` (string) | no | One of download, dataset_build, train, merge_lora, merge_models, convert, imatrix, quantize, perplexity, ctx_extend, publish, evaluate, reviews_build, reviews_baselines, reviews_score, router_train. |
| `limit` (integer) | no |  |

## `job_get`

One job: progress, loss curve, VRAM estimate, log tail, pipeline. Detalle de un trabajo.

Sinónimos: cómo va el entrenamiento, loss, curva, log, ETA, error

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `job` (string) | yes |  |
| `log_lines` (integer) | no |  |
| `curve_points` (integer) | no |  |

## `job_cancel`

Cancel a job (a training run saves a checkpoint first). Cancelar trabajo.

Sinónimos: parar, detener entrenamiento

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `job` (string) | yes |  |

## `job_finish`

Close a training here and keep its adapter. Quedarse con lo aprendido.

It is measured and saved (the best evaluation with keep_best) and its pipeline goes on. Works on a running training and on a stopped one.
Sinónimos: terminar antes de tiempo, parar y guardar, cerrar entrenamiento, early stop

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `job` (string) | yes |  |

## `job_resume`

Resume an interrupted, failed or cancelled job (training continues from its last checkpoint). Reanudar.

Sinónimos: continuar, reintentar, retomar tras reinicio

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `job` (string) | yes |  |

## `job_delete`

Delete a finished job and its log (confirm=true); artifacts are kept. Borrar trabajo.

Sinónimos: limpiar historial

Annotations: destructiveHint.

| Argument | Required | Description |
|---|---|---|
| `job` (string) | yes |  |
| `confirm` (boolean) | no |  |

## `artifacts_list`

List artifacts: bases, adapters, merges, GGUF files, matrices, Ollama tags. Lista de artefactos.

Sinónimos: mis modelos, resultados, ficheros GGUF, adaptadores, publicados

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `kind` (string) | no | One of base, adapter, merged, gguf, imatrix, ollama, ctx_variant. |
| `text` (string) | no |  |
| `pinned` (boolean/null) | no |  |
| `limit` (integer) | no |  |

## `artifact_get`

One artifact with its lineage, recipe, metrics and Galton verdict. Detalle de un artefacto.

Sinónimos: de dónde viene, con qué datos, parámetros, evaluación, linaje

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes | Artifact id or name. |

## `artifact_recipe`

Reproducible recipe of an artifact (every step from the base, dataset hashes, parameters). Receta.

Sinónimos: exportar receta, reproducir, JSON de la receta

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes | Artifact id or name. |

## `artifact_update`

Rename an artifact, edit its notes or pin it. Editar artefacto.

Sinónimos: anclar, notas, renombrar, favorito

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes |  |
| `name` (string/null) | no |  |
| `notes` (string/null) | no |  |
| `pinned` (boolean/null) | no |  |

## `artifact_delete`

Delete an artifact record (and optionally its files) (confirm=true). Borrar artefacto.

Published artifacts must be unpublished first; downloaded bases keep their files.
Sinónimos: eliminar modelo, liberar disco

Annotations: destructiveHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes |  |
| `delete_files` (boolean) | no | Also delete the files (never for a base model). |
| `confirm` (boolean) | no |  |

## `lineage_graph`

Nodes and edges of the artifact graph in columns by kind. Grafo de linaje.

Sinónimos: árbol, familia de modelos, genealogía

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `root` (string) | no | Limit to the family of this artifact. |
| `kinds` (array/null) | no |  |

## `evaluate_plan`

Say what an evaluation would compare with, and whether that file must be prepared first. Plan de evaluación.

Read-only. The reference is the base model the training started from, in the same quantization as the result, for the intents that ask whether a training helped.
Sinónimos: con qué se compara, modelo base, referencia, cuantización, antes de evaluar

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes | A GGUF or published Ollama artifact. |
| `against` (string) | no | A file to compare with; it always wins over the rule of the intent. |
| `intent` ( \| dataset \| style \| writing \| code \| context \| general \| smoke \| quant) | no | What to check. dataset: the held-out records of the dataset the result was trained on, graded by Galton's judge (the default for such a result). dataset, style, writing, code, general and smoke ask whether a training helped: the reference is the base model the training started from, in the same quantization (prepared first when it does not exist). context: the model before the context extension. quant: a plain quantization, compared with the file it was made from. |
| `suites` (array/null) | no | Galton suites; chosen from the intent when omitted. |
| `regression` (boolean) | no | With intent=dataset, also run Galton's quick general suite. |

## `evaluate_start`

Measure a GGUF or Ollama result against its reference with Galton's Hoard. Evaluar con Galton.

Verdict better, worse or no clear difference with deltas and intervals, stored on the artifact. The reference is the base model in the same quantization (queued first when missing), the file before a context extension or the parent of a plain quantization; see evaluate_plan. A result trained on a dataset is measured on its held-out records (graded by Galton's judge) plus a quick general suite for regressions.
Sinónimos: ¿es mejor que el original?, comparar, regresión, medir, prueba de estilo, contexto largo, registros reservados del dataset

Annotations: openWorldHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes | A GGUF or published Ollama artifact. |
| `against` (string) | no | A file to compare with (always wins). Empty: the reference of the intent, see evaluate_plan. |
| `intent` ( \| dataset \| style \| writing \| code \| context \| general \| smoke \| quant) | no | What to check. dataset: the held-out records of the dataset the result was trained on, graded by Galton's judge (the default for such a result). dataset, style, writing, code, general and smoke ask whether a training helped: the reference is the base model the training started from, in the same quantization (prepared first when it does not exist). context: the model before the context extension. quant: a plain quantization, compared with the file it was made from. |
| `suites` (array/null) | no | Galton suites; chosen from the intent when omitted. |
| `regression` (boolean) | no | With intent=dataset, also run Galton's quick general suite. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `publish_ollama`

Publish a GGUF as an Ollama model tagged pyg-<name>:<tag>. Publicar en Ollama.

Writes a Modelfile and runs ollama create.
Sinónimos: ollama create, usar en Faustus, exponer el modelo

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `gguf` (string) | yes |  |
| `name` (string) | no | Name part of the tag; the tag is always pyg-<name>:<tag>. |
| `tag` (string) | no |  |
| `num_ctx` (integer/null) | no |  |
| `adapter` (string) | no | A GGUF adapter artifact to load on top (ADAPTER). |
| `template` (string) | no | Chat template for the Modelfile when the GGUF has none. |
| `system` (string) | no |  |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `publish_llama`

Add a GGUF as a llama.cpp server the hub can start (never started automatically). Publicar en llama.cpp.

Sinónimos: llama-server, backend, puerto, hub, arrancar servidor

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `gguf` (string) | yes |  |
| `name` (string) | no |  |
| `ctx` (integer/null) | no |  |
| `ngl` (integer) | no |  |
| `gpu` (integer/null) | no | Allowed GPU for the server; the first allowed one when omitted. |
| `extra_args` (array) | no | Extra llama-server flags, e.g. ['--rope-scaling','yarn']. |
| `wait_s` (number) | no | Seconds to wait for the job before answering (at most 150; a larger value is cut to 150). The job keeps running in the background: when the answer says still_running, poll job_get. |

## `unpublish`

Remove a published Ollama tag or llama.cpp backend (confirm=true). Retirar publicación.

Sinónimos: ollama rm, quitar del hub, despublicar

Annotations: destructiveHint.

| Argument | Required | Description |
|---|---|---|
| `artifact` (string) | yes | The published GGUF or the Ollama artifact. |
| `target` (all \| ollama \| llama) | no |  |
| `name` (string) | no |  |
| `confirm` (boolean) | no |  |

## `settings_get`

Settings: allowed GPUs, paths, defaults for training, Galton link, publishing. Ajustes.

Sinónimos: configuración, GPUs permitidas, rutas, valores por defecto

Annotations: readOnlyHint, idempotentHint.

## `settings_set`

Change settings (allowed GPUs need confirm_reserved for the owner's GPUs). Cambiar ajustes.

Sinónimos: rango LoRA, learning rate, carpeta de trabajo, llama.cpp, Python del entorno

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `values` (object) | yes | Setting key to value, e.g. {'train.rank': 32}. |
| `confirm_reserved` (boolean) | no | Allow a GPU that belongs to the owner. Only when the owner said so. |

## `secret_set`

Store the Hugging Face token (write-only, never shown back). Guardar token.

Sinónimos: token de Hugging Face, modelos con acceso restringido

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `name` (string) | no |  |
| `value` (string) | no | The Hugging Face token; empty removes it. It is never shown back. |

## `gpu_status`

Per GPU: memory used and free, allowed or reserved, who holds leases. Estado de las GPU.

Sinónimos: VRAM libre, quién usa la GPU, leases, cola del hub

Annotations: readOnlyHint, idempotentHint.

## `capture_proxy`

Start, stop or inspect the capture proxy that records model calls as training data. Proxy de captura.

Chat-completions endpoint in front of a llama.cpp or vLLM server: it forwards each call, records the token ids and log-probabilities and builds a prefix tree per session. Point the harness at base_url (or base_url with /<session> or /<harness>/<session>).
Sinónimos: capturar turnos de Faustus, grabar llamadas, datos de entrenamiento, RL, logprobs, ids de tokens, llama-server, vLLM

Annotations: idempotentHint, openWorldHint.

| Argument | Required | Description |
|---|---|---|
| `action` (status \| check \| start \| stop \| configure) | no | status: address and counters. check: also ask the upstream which server it is. start/stop: turn the proxy on or off. configure: change the settings below without changing on/off. |
| `upstream_url` (string/null) | no | Model server to capture, e.g. http://127.0.0.1:8093 (llama.cpp) or http://host:8002 (vLLM). |
| `upstream_type` (string/null) | no | Kind of server; auto detects it. |
| `top_logprobs` (integer/null) | no | Alternatives per token asked from the server; above 1 they are stored too. |
| `faithful_sampling` (boolean/null) | no | For RL: neutralise top_k, top_p and min_p so the logged log-probabilities describe the sampling distribution. Off by default. |
| `timeout_s` (integer/null) | no |  |

## `capture_sessions`

List capture sessions with calls, tokens, reward and unverified counts. Sesiones capturadas.

Sinónimos: qué se ha capturado, arneses, rollouts, conversaciones grabadas, por fecha

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `harness` (string) | no | Only sessions of this harness. |
| `since` (number/string/null) | no | Updated since: ISO date/time or seconds since 1970. |
| `until` (number/string/null) | no | Created until: ISO date/time or seconds since 1970. |
| `limit` (integer) | no |  |
| `offset` (integer) | no |  |

## `capture_session`

One capture session as a tree of calls, or one call in full with token log-probabilities. Árbol de captura.

Each call has its parent (the call whose whole sequence is an exact prefix of its prompt), token counts, verification state and a preview.
Sinónimos: ver llamadas, ramas, prefijo, tokens, logprobs, sin verificar, plantilla

Annotations: readOnlyHint, idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `session` (string) | yes | Capture session id. |
| `node` (string) | no | A call id of the session: returns that call in full (messages, tools, tokens with log-probabilities). |
| `max_tokens` (integer) | no | Tokens of the call to list when node is given. |
| `limit` (integer) | no | Calls to list. |

## `capture_outcome`

Set the reward or outcome of a capture session (or of one call). Marcar resultado de captura.

Leave the reward empty when nothing verified the result: exports can require or skip it.
Sinónimos: recompensa, éxito, fallo, verificador, etiquetar rollout

Annotations: idempotentHint.

| Argument | Required | Description |
|---|---|---|
| `session` (string) | yes |  |
| `reward` (number/null) | no | Numeric reward of the session (or of one call when node is given). Leave empty when nothing verified the outcome. |
| `outcome` (string/null) | no | Label such as success or failure. |
| `note` (string) | no |  |
| `node` (string) | no | Set the reward of this call instead of the whole session. |
| `clear` (boolean) | no | Remove the reward and outcome. |

## `capture_export`

Export captured calls as a dataset, SFT tokens and RL tokens with logprobs. Exportar captura.

Loss mask: tokens the model sampled train, context does not. Balances by harness (balance_by_harness) and filters by session, harness, date and reward; unverified calls are left out unless asked. dry_run reports the split per harness without writing.
Sinónimos: dataset de entrenamiento desde Faustus, equilibrar por arnés, máscara de pérdida, SFT, RL, JSONL

Annotations: none.

| Argument | Required | Description |
|---|---|---|
| `sessions` (array) | no | Only these sessions; all when empty. |
| `harness` (array) | no | Only these harnesses. |
| `since` (number/string/null) | no | Only sequences whose last call is at or after this time (ISO or seconds). |
| `until` (number/string/null) | no | Only sequences whose last call is at or before this time. |
| `require_reward` (boolean) | no | Only sequences with a reward set (by capture_outcome). |
| `min_reward` (number/null) | no | Only sequences with a reward of at least this. |
| `include_unverified` (boolean) | no | Also use calls whose token ids could not be verified (off by default). |
| `loss_on` (all \| last) | no | all: every token the model sampled along the path; last: only the final call's. |
| `dedupe_shared` (boolean) | no | A token shared by several paths is trained on once (later paths keep it as context). |
| `balance_by_harness` (integer/string/null) | no | min: as many sequences per harness as the smallest one has; a number: at most that many per harness. |
| `seed` (integer) | no | Seed of the sample taken when balancing. |
| `formats` (array/null) | no | dataset: chat records registered as a dataset the trainer can use (needs dataset_name or dataset). sft: token file with input_ids and labels (-100 on context). rl: token file with loss mask, per-token log-probabilities and reward. Default: sft and rl, plus dataset when a name is given. |
| `dataset_name` (string) | no | New dataset to register the chat records in. |
| `dataset` (string) | no | Existing dataset to add a version to instead. |
| `dry_run` (boolean) | no | Only report what would be exported: sequences and loss tokens per harness, before and after balancing. Writes nothing. |

## `capture_delete`

Delete capture sessions and their calls (confirm=true). Borrar sesiones capturadas.

Datasets already exported keep their records.
Sinónimos: limpiar capturas, eliminar rollouts

Annotations: destructiveHint.

| Argument | Required | Description |
|---|---|---|
| `sessions` (array) | no |  |
| `all` (boolean) | no | Delete every session. |
| `confirm` (boolean) | no |  |

## REST routes for the UI

- `GET /api/health`, `GET /api/status`
- `GET /api/dashboard` - GPUs, running and queued jobs, recent artifacts, environment state, Galton and hub availability.
- `GET /api/ui/tools` - the catalogue for the UI.
- `POST /api/ui/call` `{name, arguments}` - any tool above, uncapped (the UI is local).
- `POST /capture/v1/chat/completions`, `POST /capture/<session>/v1/chat/completions`, `POST /capture/<harness>/<session>/v1/chat/completions`, `GET .../v1/models` - the capture proxy (chat-completions API; the session and the harness may also come from the API key or the `X-Capture-Session` and `X-Capture-Harness` headers).
- `GET /api/capture`, `POST /api/capture/proxy`, `GET /api/capture/sessions`, `GET /api/capture/sessions/{id}`, `POST /api/capture/sessions/{id}/outcome`, `POST /api/capture/export`, `DELETE /api/capture/sessions/{id}?confirm=true` - the capture tools as plain REST.
- `GET /manifest.webmanifest`, `GET /sw.js` - installable app.
