<img src="app-icon.png" width="96" alt="">

# Pygmalion's Hoard

A local studio to adapt language models (datasets, LoRA/QLoRA training, merging, quantization, publishing) with a built-in evaluation bench. [Español](README.es.md)

## What it is

Pygmalion's Hoard prepares datasets, trains LoRA and QLoRA adapters, merges adapters and whole models, extends the context window, converts to GGUF, and quantizes with an importance matrix computed on your own text. It can compare selected results and publish a chosen artifact to Ollama or register it as a llama.cpp backend. Tracked artifacts keep their lineage and their recipes can be exported.

It also contains the model test bench from the former Galton's Hoard. Training and Evaluation are independent modules in one process on port 5202 by default. Automatic evaluations controls periodic discovery, tests and housekeeping while Evaluation is enabled. All three are off on first use. Start the app from Hoard Hub and enable the functions you want at `/`. The app remembers the switches and leaves old queued jobs for explicit resumption.

It runs on your PC, uses `data/` by default, works in the browser and can be driven by an assistant over MCP. The module pages live at `/training/` and `/evaluation/`.

## What it does

### Training
- **Datasets.** Sources: loose files, a folder, JSONL or CSV, tools of other Hoard apps through the hub, and synthetic examples written by a teacher model from your own texts (they stay pending until you approve them). Ordered operations: exact and near-duplicate removal, length and language filters, masking or dropping of personal data (emails, phones, IBAN, cards, DNI/NIE/CIF), with statistics, review, editing and versions.
- **Things of the family.** Datasets and models can be looked at, taken as files (CSV or JSON; recipe or GGUF) and searched from any Hoard app. A table, a set of question cards or a text of another app becomes a dataset with `dataset_from_file`: the columns are found by their names and a taken name gets a number.
- **Training.** LoRA and QLoRA (4-bit NF4) on causal language models, with loss on assistant turns for chat data, packing for raw text, periodic evaluation when evaluation data is available, resumable checkpoints, a cosine schedule and a configurable seed. `train_plan` estimates GPU memory and time and shows which allowed GPU has enough memory.
- **Merging.** An adapter into its base without loading the whole model, or several models of the same architecture with linear, SLERP, TIES or DARE, after a compatibility check.
- **Context extension.** A copy of a model with YaRN RoPE scaling. Choose a preset (2×, 4× or 8×) or specify a larger context with `ctx_extend_start`. The studio estimates KV-cache memory by context length and can run a needle-in-a-haystack evaluation.
- **GGUF and quantization.** Conversion with the installed llama.cpp, importance matrix on a leased GPU, several quantization types at once (Q8_0 to IQ3_M) and perplexity with its error.
- **Evaluation of results.** An explicit `against` takes priority. When the intent is to measure a fine-tune, the studio uses the training base if known, matching the result's quantization and any calibration used. The pipeline can build that reference. When that base is unknown or the intent is to measure a plain quantization, the studio uses the nearest comparable ancestor and reports an error if none exists. The artifact records the verdict (better, worse, no clear difference, or no data) and the score difference interval when available.
- **Capture.** While Training is enabled, configure and start the chat-completions proxy on the Capture page. It exposes `/capture/v1/chat/completions` and session-specific URLs for agents using a llama.cpp or vLLM upstream. It records token IDs and log probabilities when available, builds a call tree per session and exports filtered training data with loss masks and any recorded rewards.
- **Publishing.** A Modelfile and `ollama create` with the tag `pyg-<name>:<tag>`, or a llama.cpp server entry in the hub's backend list (never started automatically). Unpublishing asks for confirmation.
- **Tool choice.** Teaches again the small model that chooses which of the assistant's thousands of tools each request needs: from the requests it has already solved and from ones written for the new tools, measured before and after on the newest requests. One button; the new model is put in place if it is better, and the one before can always come back. See [docs/ROUTER.md](docs/ROUTER.md).
- **Reviewer.** Learns from the reviews on the family's board which delivery will come back with changes. It reads the deliveries with the changes they cite, cuts them by date, measures simple models, trained models and any server with log-probabilities on the newest ones, and shows whether a trained one is worth using. The chosen system answers about new deliveries, with how likely and why; the hub leaves that as a note, never as a verdict. See [docs/REVIEWS.md](docs/REVIEWS.md).
- **Jobs.** Two lanes, `gpu` and `cpu`. Pipelines chain train, merge, convert, matrix, quantize, perplexity, publish and evaluate; a failure stops the rest and the pipeline can be resumed. Cancelling a training saves a checkpoint; a running or stopped training can also be closed early, keeping its best adapter and going on with the steps after it. Jobs found running after a restart are marked interrupted.
- **GPUs.** Only allowed GPUs are used, always through a lease from the family hub; GPUs reserved for the computer's owner need an explicit confirmation.
- **Lineage.** Base, adapter, merged, context variant, GGUF, matrix and Ollama artifacts form a graph with dataset hash, parameters and training summary.

### Evaluation
- Model discovery (servers, Ollama, GGUF files), suites and benchmark imports, runs with resume and reuse of previous settings, results, statistics and comparison, a results export to CSV or JSON. Open the source case from a result and return to the same result. Save a summary as a Markdown report in a family project. Create an editable regression suite from scored failures in a run or build a suite from a dataset version's held-out records. Export the training or held-out split of a dataset version as JSONL. Dataset creation can import excerpts from central memory. Publish a version's card with its origin and aggregate counts.
- Arena, routing, rule testing, simulated users, harness matrices (also along a Spanish/English language axis), a code-made video bank, a brief bench that gives the same task to several models with time, tokens, cost and a grid of results, a website-rebuild bench where models rebuild a site they can only browse and are scored by normalized SSIM per checkpoint and scripted checks, and agent campaigns (WebsiteBench among them, and a bundled persistence arena of ten long-horizon and honesty tasks with hidden checks).
- **Escalation signal.** On the Routes page or with `escalation_start` / `escalation_get`, a study asks a small model once at temperature 0 and k times sampled on the rule-checked cases of a suite, groups the samples by normalised answer and uses their semantic entropy (0 when all agree, 1 when all differ) as the signal to send a question to a larger model. It reports the AUROC of that signal against the model's failures and, per threshold, the share of questions escalated, the failures caught and the accuracy of what stays on the small model, with a suggested threshold. Studies are saved in `<data>/escalation/`.
- Answer checks outside a run: faithfulness (claim-by-claim against the context), answer relevance and similarity to a reference (ROUGE-L, word overlap or character ratio).
- RAG pipeline evaluation: measures the retriever (recall@k, MRR, nDCG), the order and the cut, and the generator (faithfulness, coverage, abstention), and attributes each failed case to the piece that lost it. It evaluates a built-in pipeline, the document RAG of a running Faustus or any pipeline behind an HTTP request.
- Suit evaluation for Darwin's Hoard: cases with executable acceptance checks, three arms (generic tools, current suit, candidate), and spread-aware aggregates. Compare acceptance checks by case and run to locate regressions and gains even when the overall score is unchanged. Export results to Darwin's Hoard or to a local JSON file.
- **Procedure evaluation for Dorian's Hoard.** `evaluate_procedure_pair` receives two procedures, test cases (input and expected file) and success checks as Atlas file references. Each procedure is applied to each input with the local model through the Hub, the JSON answer is checked (`eq`, `contains`, `gte` on a JSON pointer or dotted field) or, without checks, compared with the expected file. A JSON report goes to the request's Atlas project and the receipt points to that exact revision, with each case's result for A and B. It answers `pending` at once; `family_delivery_get` returns the same receipt for the same request id. No setup: for a request Dorian sent, the Atlas files are read and the report is filed through Dorian's loopback family route (`POST /family/comparisons/call`, limited to that request's references and project), so the app needs no Atlas membership. `PYGMALION_DORIAN_URL` overrides Dorian's address (found through the Hub, default `http://127.0.0.1:8741`).
- **Logit judge.** Score a rubric from token probabilities and compare a base model with an adapter. Set `logit.python` to a Python with the trainer dependencies, or use a server that returns log probabilities.
- **Yes/no predictors.** `verdict_compare` measures any number of predictors against known answers: ranking, precision, recall, calibration and figures per label, with intervals that resample whole groups and the paired difference with a baseline.
- **Speech-to-text bench.** The Speech page compares transcription engines on audio with reference transcripts. It reports word and character error rates, time to first text and real-time factor. Use a Python environment with the supported speech recognizer installed or configure a command engine. See [the speech bench guide](docs/evaluation/SPEECHBENCH.md).
- Training evaluations call the enabled Evaluation module in the same process. Manual evaluation remains available with Automatic evaluations off. See [docs/evaluation/API.md](docs/evaluation/API.md) for tool arguments.

### Screens
The Functions page is in Spanish. Training and Evaluation have Spanish by default, an English switch, a dark theme and layouts for desktop and phone. Training pages cover the dashboard, base models (with Hugging Face search and download), datasets, training, jobs, merging, quantization, context, lineage, capture and settings; Train opens the Reviewer and the model that chooses tools.

### Limits
- It does not install PyTorch or llama.cpp. The training, merge and probe workers run in a separate Python environment you prepare; the app tells you what is missing and the command to fix it.
- It trains only decoder language models from safetensors checkpoints that the installed `transformers` can load; pickle-based weights are refused.
- YaRN changes the configuration, not the weights; quality at the far end of the window has to be measured with the Evaluation module.
- The held-out evaluation needs a judge model configured; without it the run is refused with the setting to change.
- Training result evaluation requires the Evaluation module to be enabled. Family-app dataset sources use the Hub and the selected app. Synthetic examples need a reachable teacher model.
- The time estimate is a rough throughput constant, replaced by measurements as the job runs.
- Capture needs a llama.cpp (`llama-server`) or vLLM server it can reach; on llama.cpp, tools are rendered only by a server started with `--jinja`, and calls it cannot verify are marked unverified.

## How to run it

Requires Python 3.11 or newer. Rebuilding the web clients requires Node 22.13 or newer.

Windows:

```powershell
git clone https://github.com/Luissalet/PygmalionsHoard.git
cd PygmalionsHoard
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m pygmalion_hoard   # http://127.0.0.1:5202
```

Linux and macOS:

```sh
git clone https://github.com/Luissalet/PygmalionsHoard.git
cd PygmalionsHoard
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m pygmalion_hoard   # http://127.0.0.1:5202
```

`scripts/launch.py`, run with the same Python, starts the app or opens the running one in the browser.

The trainer environment is separate. Create it once and point `env.python` in Settings at it:

```bash
python -m venv <work>/venv
<work>/venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
<work>/venv/Scripts/python -m pip install -U transformers peft trl accelerate datasets bitsandbytes safetensors huggingface_hub gguf numpy
```

For GGUF work set `llama.bin_dir` (llama-quantize, llama-imatrix, llama-perplexity, llama-server) and `llama.src_dir` (llama.cpp sources with the conversion scripts). Settings and `env_check` show exactly what is missing.

The Training and Evaluation clients are prebuilt in `pygmalion_hoard/static` and `galton_hoard/static`. Rebuild both with `npm ci` followed by `npm run build`. The main command starts on loopback without opening a browser by default. It accepts `--port`, `--data-dir` and `--browser`. If the app already owns the preferred port, it reports the running URL and exits. If another program owns the port, it looks for a free one unless `PORT_STRICT=1`.

Set `PYGMALION_PORT` (default 5202) and `PYGMALION_DATA_DIR` to change the studio port and data root. Training reads `PYGMALION_SCHEDULER=0` to disable its background job lanes, `PYGMALION_OFFLINE=1` for offline mode in its model download and Hub integrations, `PYGMALION_WORKERS_DIR` to override its worker directory and `PYGMALION_HTTP_TIMEOUT_S` for its model download client. Supply `PYGMALION_HF_TOKEN` in the environment or save it in Settings. The studio's outer HTTP guard accepts loopback hosts. `PYGMALION_ALLOWED_HOSTS` applies to the isolated Training app factory.

Evaluation has its own `GALTON_OFFLINE`, `GALTON_SCHEDULER` and `GALTON_HTTP_TIMEOUT_S` options. `GALTON_WHISPER_PYTHON` can point the speech bench to a Python with the supported speech recognizer installed. For local logit scoring, `PYGMALION_ENV_PYTHON` is a fallback when no Python is configured or found in the default trainer location.

The default data root contains the Training database (`pygmalion.db`), dataset versions, logs, the app MCP token and `secrets.env` for the write-only Hugging Face token saved in Training settings. The `paths.work` setting controls where downloaded models and job outputs go. Evaluation uses the `evaluation/` subfolder by default. The `modules.json` file in the data root records the enabled modules and their data locations. To adopt a pre-existing Evaluation folder in place, run `python scripts/adopt_evaluation.py --evaluation-data <folder>`. Pass `--data-dir` if you use a custom studio data root. The helper maps the folder and sets all modules to off without copying or converting data. See [docs/FUSION.md](docs/FUSION.md).

## Connection with Faustus and Hoard Hub

**Family addresses.** `faustus-plugin.json` declares `x-family.open`, so the Hub's palette and search open the exact item: a job (`hoard://pygmalion/job/<id>`), a base model (`.../model/<id>`), a produced artifact (`.../artifact/<id>`), a dataset (`.../dataset/<id>`) and a capture session (`.../capture/<id>`) open in `/training/`, and the work of the hosted Evaluation module opens in `/evaluation/` (`hoard://galton/run/<id>`, `suite`, `matrix`, `brief-run`, `web-run`, `video-run`, `agent-campaign`).

- `faustus-plugin.json` is the manifest. Run `python mcp_server.py` for the `pygmalion-hoard` stdio bridge. It lists the static catalogue without opening databases or starting modules. Calls go to the running app with its MCP token. The bridge looks for `mcp-token` in the configured data directory. With the default directory, the path is `data/mcp-token`. Set `PYGMALION_URL` for a different loopback URL and match `PYGMALION_DATA_DIR` to the app's data root or set `PYGMALION_TOKEN_FILE` for a separate token file.
- Training tools that accept `wait_s` wait for at most 150 seconds. Evaluation tools have their own limits in their argument schemas. Training delete tools require `confirm=true`. Allowing a GPU reserved for the computer's owner requires `confirm_reserved=true` and the owner's permission.
- A "Faustus" button opens the family's shared assistant panel, carrying the base model, dataset, job or artifact on screen and unsaved training fields; lists refresh after each turn.
- GPU leases and the configured global model service come from the hub. The app carries skills for connected agents (`model-finetune-and-eval`, `eval-harness`, `prompt-optimizer`, `measured-improvement`, `cross-model-review`).
- Details opened from a family address show **Related across the family**. Evaluation reports saved to a family project are stored in Atlas with a link back to the run.
- The manifest's `x-knowledge` block tells the family's central memory what this app knows: it writes `dataset` (published version cards), emits `pygmalion.job.done`, `galton.job.done` and `galton.agentbench.finished`, and its catalog may read the `artifacts`, `dataset_versions`, `datasets` and `jobs` tables without their free-text and path columns (see the Hub's docs/KNOWLEDGE.md).

Training tools (67): `pygmalion_overview`, `env_check`, `bases_list`, `base_get`, `hf_search`, `base_download`, `datasets_list`, `dataset_get`, `dataset_export`, `dataset_memory_search`, `dataset_publish`, `dataset_build_suite`, `dataset_create`, `dataset_from_file`, `dataset_records`, `dataset_review`, `dataset_preview_source`, `dataset_apply`, `dataset_delete`, `train_plan`, `train_start`, `router_view`, `router_train`, `router_use`, `reviews_view`, `reviews_build`, `reviews_train`, `reviews_score`, `reviews_report`, `reviews_serve`, `reviews_predict`, `reviews_forget`, `merge_check`, `merge_lora_start`, `merge_models_start`, `ctx_extend_start`, `ctx_fit`, `convert_start`, `quantize_start`, `perplexity_start`, `jobs_list`, `job_get`, `job_cancel`, `job_finish`, `job_resume`, `job_delete`, `artifacts_list`, `artifact_get`, `artifact_recipe`, `artifact_update`, `artifact_delete`, `lineage_graph`, `evaluate_plan`, `evaluate_start`, `publish_ollama`, `publish_llama`, `unpublish`, `settings_get`, `settings_set`, `secret_set`, `gpu_status`, `capture_proxy`, `capture_sessions`, `capture_session`, `capture_outcome`, `capture_export`, `capture_delete`. Arguments in [docs/API.md](docs/API.md).


Module controls are `pygmalion_modules` and `pygmalion_set_module` for `training`, `evaluation` and `automation`. Evaluation tools with conflicting names use `evaluation_settings_get`, `evaluation_settings_set` and `evaluation_gpu_status` on the combined surface.

The local HTTP API exposes `GET /api/health`, `GET /api/modules`, `PUT /api/modules/{key}` with `{"enabled": true}` or `{"enabled": false}`, and `POST /api/modules/stop-all`. Discover the combined catalogue with `GET /api/agent/tools` and call a tool with `POST /api/agent/call`, a bearer token from the app and `{"name": "<tool>", "arguments": {}}`. Calling a tool for a disabled module returns HTTP 409.

<details>
<summary>Evaluation tools (152)</summary>

`galton_overview`, `galton_status`, `models_list`, `models_refresh`, `model_get`, `model_add`, `model_update`, `model_remove`, `suites_list`, `suite_get`, `case_get`, `suite_create`, `suite_update`, `suite_duplicate`, `suite_remove`, `case_add`, `case_update`, `case_remove`, `cases_import`, `benchmark_import`, `case_try`, `escalation_start`, `escalation_get`, `checkers_list`, `answer_check`, `run_plan`, `run_start`, `run_status`, `run_cancel`, `run_discard`, `run_restore`, `run_resume`, `runs_list`, `run_results`, `run_results_export`, `run_report_targets`, `run_report_save`, `run_regression_suite`, `galton_run`, `measure_new`, `judge_run`, `leaderboard`, `compare`, `gates_correlation`, `recommend`, `routes_get`, `routes_publish`, `arena_next`, `arena_vote`, `arena_ratings`, `settings_get`, `settings_set`, `gpu_status`, `notices_list`, `housekeeping_run`, `rulebench_tasks`, `rulebench_score`, `harness_catalog`, `harness_matrix_start`, `harness_matrix_status`, `harness_matrix_result`, `harness_cell`, `harness_matrix_cancel`, `harness_matrix_list`, `langbench_task`, `langbench_judge`, `videobench_catalog`, `videobench_prompt`, `videobench_start`, `videobench_status`, `videobench_result`, `videobench_item`, `videobench_cancel`, `videobench_list`, `briefbench_catalog`, `briefbench_brief`, `briefbench_start`, `briefbench_status`, `briefbench_result`, `briefbench_item`, `briefbench_cancel`, `briefbench_list`, `briefbench_delete`, `webrebuild_catalog`, `webrebuild_site`, `webrebuild_start`, `webrebuild_status`, `webrebuild_result`, `webrebuild_item`, `webrebuild_code`, `webrebuild_cancel`, `webrebuild_list`, `webrebuild_delete`, `webrebuild_score`, `webrebuild_websitebench`, `speechbench_engines`, `speechbench_corpus`, `speechbench_start`, `speechbench_result`, `speechbench_list`, `speechbench_cancel`, `logit_judge_run`, `logit_judge_result`, `logit_judge_list`, `logit_judge_probe`, `logit_judge_cancel`, `logit_judge_delete`, `verdict_compare`, `verdict_result`, `verdict_list`, `verdict_delete`, `agentbench_catalog`, `agentbench_start`, `agentbench_status`, `agentbench_result`, `agentbench_cell`, `agentbench_trial`, `agentbench_sync`, `agentbench_cancel`, `agentbench_list`, `tournament_table`, `tournament_duel`, `tournament_export`, `tournament_note`, `tournament_note_remove`, `pygmalion_suit_eval_define`, `pygmalion_suit_library`, `pygmalion_suit_eval_list`, `pygmalion_suit_eval_get`, `pygmalion_suit_eval_record`, `pygmalion_suit_eval_check`, `pygmalion_suit_eval_score`, `pygmalion_suit_eval_export`, `pygmalion_suit_eval_delete`, `rag_sets`, `rag_set_save`, `rag_set_get`, `rag_set_delete`, `rag_cases_generate`, `rag_case_save`, `rag_cases_review`, `rag_case_remove`, `rag_probe`, `rag_run_start`, `rag_run_status`, `rag_run_result`, `rag_run_list`, `rag_run_cancel`, `rag_run_delete`, `rag_compare`, `evaluate_procedure_pair`, `family_delivery_get`

</details>

## Project layout

| Path | Contents |
| --- | --- |
| `pygmalion_hoard/` | Python package: API, training, jobs, lineage, capture, static UI |
| `galton_hoard/` | Evaluation module |
| `client/`, `evaluation-client/` | Training and evaluation interfaces |
| `mcp_server.py` | MCP stdio bridge |
| `faustus-plugin.json` | Faustus plugin manifest |
| `compatibility/` | Compatibility manifests for former app identities |
| `scripts/` | Launcher, API doc generator, adoption helper |
| `docs/` | Architecture, fusion and API references |
| `provenance/` | Source inventory |
| `tests/`, `evaluation_tests/`, `fusion_tests/` | Test suites |

## Development

```bash
python -m pytest tests evaluation_tests fusion_tests --import-mode=importlib
python scripts/gen_api_doc.py --check                        # check the Training API reference
python scripts/evaluation/gen_api_doc.py --check             # check the Evaluation API reference
npm run build                                              # rebuild both web clients
```

To regenerate the Training API reference in `docs/API.md`, run `python scripts/gen_api_doc.py`.

FastAPI, SQLite (WAL) and a two-lane job manager; React 19, Vite and Tailwind for the UI. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [AGENTS.md](AGENTS.md). Licence: MIT.

The read-only `pygmalion_link_health` tool returns the app ID and its HTTP status with an authenticated, argument-free call without opening datasets or starting training and evaluation engines.
