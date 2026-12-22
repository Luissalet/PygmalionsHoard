# Training and evaluation fusion

Pygmalion owns the native Galton package and source UI, licensed MIT; source revision/repository are recorded in `provenance/galton/source.json`, with original licence and NOTICE. No runtime import, server process or socket depends on the former checkout. The module lifetime/stream dispatcher derives from the family's reviewed Talos implementation and is adapted here. Package discovery includes both owned engines and their static/suite assets.

## Lifetimes

`python -m pygmalion_hoard` launches `fusion.app:create_app`. Import/listing the MCP catalogue reads shipped JSON only. The shell opens neither domain database until its module is enabled. Training, evaluation and automatic evaluation are independently persisted; empty `enabled` is the default. Automatic evaluation is a live scheduler pause overlay, leaving prior settings intact. Manual evaluation jobs remain available with this switch OFF. The overlay also blocks automatic discovery and housekeeping. Historical pending work is not resumed: training keeps an in-memory set of old queued IDs (explicit resume releases the hold); evaluation does not requeue runs/matrices/campaigns on open.

The native `NativeGalton` facade implements the original evaluator's call/available/clock/sleep contract and invokes the incorporated tool handlers synchronously in process. It never uses the Hub proxy, old URL/token or an HTTP socket. Native calls retain the `pygmalion` caller on evaluation runs and translate evaluation errors into the training evaluator’s expected error type, preserving recoverable comparison/regression handling. Existing standalone transport code remains for isolated source regression, outside the production wiring. GPU coordination and model-provider implementations are retained.

OFF is saved before waiting. Native API requests share a lifetime and tracked streams are cancelled on stop; regular requests drain. Native calls from training workers acquire an active-call count; closing evaluation refuses new calls and drains the old ones before its database closes. Services cancel/join job lanes, matrices and agent campaigns before database close. Lifespan shutdown runs in a worker thread so the ASGI event loop stays responsive. If a worker exceeds its join deadline, the database remains open and shutdown stays pending; another disable retries cleanup rather than claiming OFF. No shared model server is killed.

## Data

`data/modules.json`: `{ "enabled": [], "data_paths": { "training": "<original Pygmalion data>", "evaluation": "<original Galton data>" } }`. Training defaults to the current data folder. Evaluation defaults to `data/evaluation` for clean installs. Existing installations select the original Galton directory explicitly using `scripts/adopt_evaluation.py`. This writes only the map, never opens/copies/migrates an engine database. On explicit evaluation activation, the original data folder’s parent `.env` is read in place for Galton secrets, without copying or logging it; the process environment still takes precedence. Tokens, datasets, artifacts, lineages, model files, results and suites remain in place. Once a user enables an engine, its normal source migrations and interrupted-run bookkeeping apply.

## Surfaces

- `/`: Training or Evaluation, whichever is on (first the one with something under way), or Functions when both are off; `/functions`: Functions; `/api/modules`, `/api/modules/{id}`, `/api/modules/stop-all`.
- `/training/`: native training SPA/API; `/evaluation/`: native evaluation SPA/API. Same origin, one ASGI process, no iframes. Source clients are compiled with explicit bases and API prefixes.
- `/capture/...`: compatibility route into training, OFF when training is disabled.
- Root `/api/agent/tools` and `/api/agent/call`: 197 tools, including independent-module controls.
- The three conflicting evaluation tool names gain `evaluation_`: settings_get, settings_set, gpu_status. Their schemas and native names are unchanged inside `/evaluation/api/agent/`.
- Existing native source API documentation: `API.md` (63 training tools), `evaluation/API.md` (152 evaluation tools). The committed combined schema lives in `pygmalion_hoard/fusion/catalog.json`; tests compare every entry to both original catalogues.
- `run_results_export` prepares complete stored metadata as CSV/JSON texts from the same collection, without running models or including answers. The run page consumes the existing uncapped UI bridge; agent/MCP keep their current context cap. Read intervals on active runs are not atomic snapshots. Its failure predicate matches the visible run table, including pending/unavailable rows when not passed or skipped.

`run_regression_suite` copies each saved failed case once into an editable suite for the selected contestant or the entire run. It preserves current case definitions and their answer budgets.

## Verification

Run `python -m pytest tests evaluation_tests fusion_tests --import-mode=importlib` for the CPU suite with fake workers and synthetic data. The stdio and shared bridge tests compare the catalogues with the running studio. The fusion tests verify catalogue coverage against both native registries.

The command-engine speech bench test launches a Python process for each of two synthetic WAV files. Its 90-second deadline covers both 30-second command timeouts with time for startup and result writes. The test checks both transcripts completed successfully and the corpus word error rate is zero.

Build both native clients with `npm run build` and check both API docs generators. Inspect Functions on desktop and mobile, and navigate to each native page after explicitly enabling its module. A source regression does not certify inference quality of a real model.

## Assistant conversation spaces

Native `/training/api/copilot/*` and `/evaluation/api/copilot/*` dispatch to their own active engine, without redirecting to the shell. The canonical shared launcher may request root `/api/copilot/info` and `/api/copilot/proxy`: the shell selects the native engine only when Referer belongs to this same origin and points inside `/training/` or `/evaluation/`. Root/no-module requests retain the central shell assistant. Shared launcher/panel assets may use the central route.

Each native engine keeps its original `app_id`, `tool_server_id` and the existing `copilot-space-id` from its mapped data folder; context fields remain intact and the native relay applies its own origin. A request for a disabled module returns409 before reading its token/history or opening its engine. Neither discovery nor assistant queries enable a module. This is product routing only; the shared SDK and compiled client code remain unchanged.

- Root `/api/agent/tools` and `/api/agent/call`: 189 tools, including independent-module controls and the passive link health probe.

### Sonda HTTP de Galton / Galton HTTP link probe

`GET /evaluation/api/agent/tools` anuncia `galton_link_health`.
`POST /evaluation/api/agent/call` la atiende con el token del propietario y
argumentos vacíos aun con el módulo desactivado. Comprueba la conexión con la
identidad de compatibilidad sin activar el motor ni registrar una operación.

The same HTTP endpoints advertise and run the probe with the owner's bearer
token and empty arguments, even with the module switched off. It checks the
compatibility link without starting the engine or logging a workload.
