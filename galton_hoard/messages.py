"""Messages the UI shows, as a stable ``key`` plus parameters.

The API keeps an English sentence in every message: assistants read it as it is. The UI is Spanish first, so each message also carries a
``key`` and its ``params``, and the client formats them through its own translation table (``msg_<key>``, ``err_<key>``, ``hint_<key>`` and
``notice_title_<kind>`` / ``notice_body_<kind>`` in ``client/src/i18n.js``). A test checks that every key defined here exists in both languages
with the same placeholders.

Three catalogues:

* ``ERRORS``: ``key -> (message, hint)`` for ``GaltonError``. ``GaltonError("invalid", "no_suite", ref="x")`` formats both from the keyword arguments.
* ``TEXTS``: ``key -> sentence`` for warnings, notes, plan lines, "runs on" lines and stored run errors.
* ``NOTICES``: ``kind -> (title, body)`` for the notices of the Panel.

Parameters are plain values: numbers are rounded where they are shown, lists are joined into one string. Placeholders are bare names (no
format specs), so that the client can fill them in without Python.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

KEY = re.compile(r"^[a-z][a-z0-9_]*$")

# ------------------------------------------------------------------------------------------------- errors: key -> (message, hint)
ERRORS: dict[str, tuple[str, str]] = {
    # suites, cases and the importer
    "rapida_pick_missing": ("rapida picks a case that does not exist: {suite} / {title}", ""),
    "no_suite": ("No suite '{ref}'.", "List suites with suites_list."),
    "suite_builtin": ("{name} is a built-in suite and cannot be changed.", "Copy it with suite_duplicate and edit the copy."),
    "suite_empty": ("Suite {name} has no cases.", "Add cases with case_add or import some."),
    "no_suite_chosen": ("Choose at least one suite.", "List suites with suites_list."),
    "no_case": ("No case {id}.", "List the cases of a suite with suite_get."),
    "case_images": ("The case has {n} image(s).", ""),
    "case_invalid": ("The case is not valid: {problems}", ""),
    "case_duplicate_title": ("The suite already has a case titled '{title}'.", "Pick another title, or change the existing case with case_update."),
    "give_case_or_prompt": ("Give a saved `case` or a draft `prompt`.", ""),
    "shorthand_needs_value": ("The checker shorthand '{text}' needs a value after the colon.",
                              "Examples: exact:Madrid, contains:uno|dos, number:42, regex:^\\d+$, judge:Es claro y correcto."),
    "shorthand_unknown": ("Unknown checker shorthand '{kind}'.", "Use exact, contains, any, number, choice, regex, math, judge or none."),
    "not_a_number": ("'{value}' is not a number.", ""),
    "regex_invalid": ("The regular expression is not valid: {detail}", ""),
    "row_no_prompt": ("The row has no prompt (columns: prompt, pregunta, question, input or text).", ""),
    "checker_json": ("The checker is not valid JSON: {detail}", ""),
    "weight_number": ("The weight must be a number.", ""),
    "import_empty": ("There is nothing to import.", "Give JSONL (one JSON object per line) or CSV with a header row."),
    "json_array_invalid": ("The JSON array is not valid: {detail}", ""),
    "import_format": ("format must be auto, jsonl or csv.", ""),
    "import_rows": ("At most {max} rows per import.", "Split the file."),
    "give_text_or_path": ("Give either `text` or `path`.", ""),
    "import_file_missing": ("No such file: {path}", "Give the absolute path of an existing file."),
    "import_file_big": ("Import files can be at most 5 MB.", ""),
    "external_offline": ("{file} is not on this computer and this instance runs offline (demo or test mode): it cannot be downloaded.", "Run Galton normally, or put the verified file in the external/ifmtbench folder of the data folder."),
    "external_download_failed": ("Could not download {url}: {detail}", "Check the connection and try again; nothing was stored."),
    "external_sha_mismatch": ("{file} does not match the pinned SHA-256 (expected {expected}…, got {found}…); it was not stored.", "The source changed or the download was corrupted. Try again; if it persists, the pinned checksums in ifmtbench.py need updating."),
    "external_suite_exists": ("A suite named '{name}' already exists.", "Give another name, or remove the old one with suite_remove."),
    "external_empty_sample": ("per_type and multi are both 0: there is nothing to import.", "Ask for at least one case."),
    "external_no_rows": ("The data holds no usable rows.", "Run again with refresh=true to download a clean copy."),
    "image_not_absolute": ("The image path must be absolute: {path}", ""),
    "image_missing": ("No such image: {path}", ""),
    "image_too_large": ("Images can be at most 10 MB.", ""),
    "image_type": ("{name} is not a PNG, JPEG, WebP or GIF image.", ""),
    # models
    "no_model": ("No model matches '{ref}'.", "List models with models_list."),
    "no_model_refresh": ("No model matches '{ref}'.", "List models with models_list, or run models_refresh."),
    "no_model_spec": ("No model matches '{ref}'.", "List the models with models_list, or give a spec like {{kind: 'gguf', path: ...}}."),
    "no_model_chosen": ("Choose at least one model.", "List models with models_list."),
    "model_disabled": ("{name} is disabled.", "Enable it with model_update."),
    "model_gone": ("{name} is no longer installed.", "Refresh the models, or pick another."),
    "model_busy_run": ("{name} is being measured right now.", "Cancel the run first."),
    "model_file_gone": ("The model file is gone: {path}", "Refresh the models."),
    "size_unknown": ("The size of {name} is unknown.", "Refresh the models, or check that the file still exists."),
    "remote_ok_local": ("{name} is a local model: remote_ok only applies to remote endpoints.", ""),
    "remote_not_allowed": ("{name} is a remote endpoint and was not enabled for measuring.",
                           "Remote calls can cost money and send prompts off this computer: enable it explicitly with model_update remote_ok=true."),
    "compare_same_model": ("Pick two different models.", ""),
    "contestant_spec": ("A contestant is an id, a name or a spec object.", ""),
    "unknown_kind": ("Unknown contestant kind '{kind}'.", "Use gguf, ollama or server."),
    "gguf_needs_path": ("A gguf contestant needs `path`.", "Give the absolute path of the .gguf file."),
    "path_not_absolute": ("`path` must be absolute: {path}", "Use the full path, for example D:\\models\\model.gguf."),
    "file_missing": ("No such file: {path}", "Check the path."),
    "file_unreadable": ("Cannot open {path}: {detail}", "Check the path and that the file is readable."),
    "is_projector": ("{name} is a vision projector, not a model.", "Give the model file; the projector goes in `mmproj`."),
    "no_projector": ("No such projector file: {path}", ""),
    "ollama_needs_model": ("An ollama contestant needs `model`.", ""),
    "ollama_not_installed": ("Ollama model '{model}' is not installed (no manifest found).", "Run models_refresh, or check the name with `ollama list`."),
    "server_needs_url_model": ("A server contestant needs `url` and `model`.", ""),
    "add_model_args": ("Give either `url` (a running server) or `path` (a .gguf file).", ""),
    "url_scheme": ("`url` must start with http:// or https://.", ""),
    "offline_no_probe": ("This instance runs offline (demo or test mode): servers cannot be probed.", ""),
    "server_no_answer_kind": ("{url} does not answer as a chat-completions server (llama-server and similar) or as Ollama.", "Check the address and that the server is running."),
    "server_pick_model": ("Say which `model` to use.", "The server offers: {options}."),
    "server_lacks_model": ("The server does not list '{model}'.", "It offers: {options}."),
    "unknown_api": ("Unknown API kind '{api}'.", "Use 'openai' or 'ollama'."),
    "no_vision": ("{name} has no vision and the case has an image.", "Pick a model with vision."),
    # servers and runs
    "server_no_answer": ("The server {url} does not answer.", "Start it, or refresh the models; it may have moved to another port."),
    "server_changed": ("The server at {url} now serves {model}; refresh the models.",
                       "This entry measures {expected}. models_refresh gives the model that is served now its own entry; this one keeps its history and comes back when the server serves it again."),
    "server_unverified": ("The server at {url} did not answer when the last {n} result(s) were to be checked, so they were not stored.", "Start the server and run it again."),
    "model_not_served": ("{name} is not served now: the server at {url} serves {model}.",
                         "Refresh the models, start {name} on that server again, or pick the model that is served now."),
    "server_busy": ("The server {url} stayed busy with somebody else's requests for {limit} s, so the run stopped waiting for it.",
        "Run it again later, or raise runner.wait_idle_max_s (0 waits for ever); Galton does not compete with your chats."),
    "ollama_not_loaded": ("{name} is not loaded in Ollama and loading it is switched off.",
                          "Enable runner.allow_ollama_load, or measure it through llama.cpp (the file-based entry of the same model)."),
    "load_local_off": ("{name} would have to be loaded on this PC, and this run does not load models.",
                       "Start it on a server first, or run it yourself: the watch only loads models on this PC when watch.load_local is on."),
    "ollama_no_answer": ("Ollama at {url} does not answer.", "Start Ollama, or refresh the models."),
    "no_llama_server": ("llama-server was not found (looked for {where} and for llama-server on PATH).",
                        "Set the path of llama-server in Settings > Runner, or run the model on a server that is already up."),
    "ports_busy": ("Ports 8091-8099 are all in use.", "Stop the llama-server processes that Galton left running (see servers.json) or wait for a run to end."),
    "server_start_failed": ("Could not start llama-server: {detail}", "Check the llama-server path in Settings."),
    "cancelled_loading": ("Cancelled while the model was loading.", ""),
    "server_exited": ("llama-server exited with code {exit_code} while loading.", "Last log lines: {log_tail}"),
    "server_not_ready": ("llama-server did not become ready within {seconds} s.", "Last log lines: {log_tail}"),
    "no_run": ("No run {id}.", "List runs with run_status."),
    "run_not_finished": ("Run {id} is still {state}.", "Cancel it with run_cancel and discard it once it has stopped."),
    "run_not_resumable": ("Run {id} is {state}, so it cannot be continued.",
                          "Only a run that failed or was cancelled can be continued: a finished run has nothing left, and one that is still going is not interrupted."),
    "run_discarded_not_resumable": ("Run {id} was discarded, so it cannot be continued.", "Restore it with run_restore first, or start a new run."),
    "run_nothing_left": ("Nothing is left to continue in run {id}: every case was already measured for the models as they are now.", "Start a new run if you want to measure them again."),
    "no_run_contestant": ("No contestant {contestant} in run {run}.", ""),
    "no_runs": ("There are no runs yet.", "Start one with run_start."),
    "run_unknown_settings": ("Unknown run settings: {names}.", "Known: {options}."),
    # GPUs
    "no_nvidia": ("No NVIDIA GPU was found (nvidia-smi gave no inventory).",
                  "Install the NVIDIA driver or run the model on a server that is already up (a server contestant)."),
    "allowed_missing": ("None of the allowed GPUs ({allowed}) exists on this computer.", "Choose the GPUs to use in Settings > GPUs."),
    "gpu_capacity": ("The model needs about {need_gb} GB and the allowed GPUs {present} hold {capacity_gb} GB in total.",
                     "Use a smaller quantisation or a shorter context, or allow another GPU in Settings (the owner's GPUs are reserved)."),
    "lease_refused": ("The GPU hub refused the lease: {reason}", "The model cannot fit on that GPU even when it is empty."),
    "lease_not_allowed": ("The lease landed on GPU {granted}, which is not in the allowed list {allowed}.", "Galton never uses a GPU outside Settings > GPUs; nothing was loaded."),
    "cancelled_waiting_gpu": ("Cancelled while waiting for a GPU.", ""),
    "no_gpu_free": ("No allowed GPU has {need_gb} GB free.", "Wait for the other job to finish, free memory, or try again later."),
    "cpu_no_ram": ("The model needs about {need_gb} GB of memory to run on the CPU and only {free_gb} GB are free.", "Close other programs, or wait until memory is free."),
    "no_gpu_free_waited": ("No allowed GPU has {need_gb} GB free after waiting.", "Wait for the other job to finish, free memory, or try again later."),
    "gpu_reserved": ("GPU {gpus} is reserved for the owner of this computer.", "Repeat the call with confirm_reserved=true only if the user explicitly allowed it."),
    # settings
    "setting_bool": ("{setting} must be true or false.", ""),
    "setting_number": ("{setting} must be a number.", ""),
    "setting_range": ("{setting} must be between {low} and {high}.", ""),
    "setting_choice": ("{setting} must be one of {options}.", ""),
    "setting_intlist": ("{setting} must be a list of whole numbers.", ""),
    "setting_intlist_range": ("{setting}: {number} is out of range.", ""),
    "setting_object": ("{setting} must be an object.", ""),
    "setting_unknown_field": ("Unknown field {name} in {setting}.", "Known: {options}."),
    "setting_field_number": ("{setting}.{name} must be a number.", ""),
    "setting_field_range": ("{setting}.{name} must be between {low} and {high}.", ""),
    "setting_type": ("Unsupported setting type for {setting}.", ""),
    "setting_unknown": ("Unknown setting {setting}.", "Known: {options}."),
    # arena, board, routes, tools
    "arena_bad_vote": ("vote must be one of {options}.", ""),
    "arena_no_pair": ("No arena pair {pair}.", "Ask for a pair with arena_next."),
    "arena_already_voted": ("That pair already has a vote.", "Ask for a new pair with arena_next."),
    "unknown_category": ("Unknown category '{category}'.", "Use one of: {options}."),
    "rulebench_no_task": ("No rule-bench task '{task}'.", "Known: {options}."),
    "rulebench_code_off": ("Scoring runs the answer's code and code execution is switched off (checks.allow_code_execution).", "Turn it on in the settings if the user asks for it."),
    "unknown_task_category": ("Unknown task category '{category}'.", "Use one of: {options}."),
    "nothing_to_publish": ("There is nothing to publish: no task category has enough checked cases.",
                           "Run suites on your models first (see recommend or run_start); a category needs at least routes.min_cases checked cases."),
    # harness bench
    "hb_unknown_harness": ("Unknown harness '{ref}'.", "Use one of: {options}. A command-line harness is written cli:<name>."),
    "hb_no_matrix": ("No harness matrix {id}.", "List them with harness_matrix_list."),
    "hb_no_matrices": ("No harness matrix has been run yet.", "Start one with harness_matrix_start."),
    "hb_no_task": ("No harness-bench task '{task}'.", "Known: {options}."),
    "hb_no_tasks": ("No harness-bench task matches that selection.", "See harness_catalog for the ids and kinds."),
    "hb_external_off": ("Command-line harnesses are switched off (harnessbench.allow_external).", "Turn it on in the settings only if the user asks: it runs the configured commands on this computer."),
    "hb_external_unknown": ("No command-line harness '{name}' is configured.", "Configured: {options}. Add one to the setting harnessbench.external."),
    "hb_external_disabled": ("The command-line harness '{name}' is commented out in harnessbench.external.", "Remove the leading # from its line in the settings."),
    "hb_too_many": ("That matrix would run {n} trials; the limit is {max}.", "Choose fewer models, harnesses or tasks, or a smaller k."),
    "hb_unknown_lang": ("Unknown language '{lang}'.", "The language bench has: {options}."),
    "hb_lang_needed": ("Task '{task}' belongs to the language bench and needs a language.", "Pass langs, for example [\"es\", \"en\"]."),
    "hb_no_task_lang": ("Task '{task}' is not part of the language bench.", "With langs set, choose among: {options}."),
    "hb_no_cell": ("Matrix {id} has no trials of model '{model}' with harness '{harness}'.", "Check the names in harness_matrix_result."),
    "hb_no_model_in_matrix": ("Model '{model}' is not part of matrix {id}.", "Check the names in harness_matrix_result."),
    "vb_no_run": ("No video-bank run {id}.", "List them with videobench_list."),
    "vb_no_item": ("Run {id} has no item for the brief {prompt}.", "Take the brief ids from videobench_result."),
    "vb_no_prompt": ("No video brief '{id}'.", "Browse them with videobench_catalog."),
    "vb_no_prompts": ("No brief matches.", "Relax the category, tag or standalone filter, or name the brief ids."),
    "vb_too_many": ("{n} briefs is too many (the limit is {max}).", "Choose fewer."),
    "vb_no_browser": ("No Python with Playwright was found to render the animations.", "Install Playwright and Chromium in some Python and set its path in videobench.browser_python."),
    "vb_browser_start": ("The renderer could not be started with {python}: {error}.", "Check videobench.browser_python."),
    "vb_no_file": ("The file {name} does not exist for this item.", "Ask videobench_item which files it has."),
    "vb_run_active": ("The run {id} is still working.", "Cancel it first."),
    "bk_no_run": ("No brief-bench run {id}.", "List them with briefbench_list."),
    "bk_no_item": ("Run {id} has no result for the brief {brief} and the model {model}.", "Take the ids from briefbench_result."),
    "bk_no_brief": ("No brief '{id}'.", "Browse them with briefbench_catalog, or give the brief text."),
    "bk_no_briefs": ("Give at least one brief.", "Name brief ids from briefbench_catalog or write the text in `brief`."),
    "bk_too_many_briefs": ("{n} briefs is too many (the limit is {max}).", "Choose fewer."),
    "bk_no_models": ("Give at least one model.", "Name models from models_list, or a command-line agent as cli:<name>."),
    "bk_too_many_models": ("{n} models is too many (the limit is {max}).", "Choose fewer."),
    "bk_no_cli": ("There is no command-line agent '{name}'.", "Add a line `name = command` to the briefbench.cli setting."),
    "bk_cli_judge": ("A command-line agent cannot be the judge.", "Choose a model from models_list."),
    "bk_no_browser": ("No Python with Playwright was found to render the pages.", "Install Playwright and Chromium in some Python and set its path in briefbench.browser_python."),
    "bk_browser_start": ("The renderer could not be started with {python}: {error}.", "Check briefbench.browser_python."),
    "bk_no_file": ("The file {name} does not exist for this result.", "Ask briefbench_item which files it has."),
    "bk_run_active": ("The run {id} is still working.", "Cancel it first."),
    "bk_bad_price": ("The price for '{model}' is not valid.", "Give `input` and `output` as numbers: the price per million tokens."),
    "bk_bad_kind": ("The kind '{kind}' is not valid.", "Use page (an HTML page, rendered) or text."),
    "wr_no_task": ("No reference site '{id}'.", "Browse them with webrebuild_catalog, or give a site by URL."),
    "wr_no_tasks": ("Give at least one site.", "Name site ids from webrebuild_catalog or give a site by URL."),
    "wr_too_many_tasks": ("{n} sites is too many (the limit is {max}).", "Choose fewer."),
    "wr_bad_url": ("The address '{url}' is not a site URL.", "Give an http or https address of a site that is running."),
    "wr_bad_case": ("A case is not valid: {error}.", "Each case needs an id and a list of steps with one known step kind each."),
    "wr_no_run": ("No website-rebuild run {id}.", "List them with webrebuild_list."),
    "wr_no_item": ("The run has no result for the site {task} and the model {slot}.", "Take the ids from webrebuild_result."),
    "wr_no_file": ("The file {name} does not exist for this result.", "Ask webrebuild_item which files it has."),
    "wr_run_active": ("The run {id} is still working.", "Cancel it first."),
    "wr_browser_failed": ("The browser could not be started: {error}.", "Check webrebuild.browser_python: a Python with Playwright and Chromium."),
    "wr_wb_fetch": ("The WebsiteBench files could not be downloaded: {error}.", "Check the network and try again."),
    "wr_wb_schema": ("The WebsiteBench index has an unknown format ({schema}).", "Galton reads release index v1."),
    "wr_wb_no_task": ("WebsiteBench has no task '{id}'.", "List them with webrebuild_websitebench."),
    "wr_wb_not_imported": ("The files of the WebsiteBench task {id} are not in the data folder.", "Import them with webrebuild_websitebench action=import."),
    "bk_brief_text": ("The brief needs a prompt of at least 10 characters.", ""),
    "vb_cases": ("The cases must be a list with 1 to {max} entries.", "Give each case an id and y (1 or 0)."),
    "vb_case_shape": ("Case {n} has no id, repeats one or its y is not 0 or 1.", "Each case has id, y and optionally group, label and part."),
    "vb_systems": ("The systems must be a list with 1 to {max} entries.", "Give each system a name and its scores by case id."),
    "vb_system_shape": ("System {n} has no name, repeats one or has no scores.", "Each system has name and scores, a probability per case id."),
    "vb_test_too_small": ("Too few test cases that every system scored, or all with the same answer.", "At least 10 cases of the test part, with both answers."),
    "vd_no_run": ("No verdict comparison {id}.", "List them with verdict_list."),
    "lj_rubric_empty": ("The rubric has no questions.", "Give a list of questions, each with id, type, instructions and options."),
    "lj_too_many_questions": ("{n} questions is too many (the limit is {max}).", "Split the rubric into several runs."),
    "lj_question_shape": ("Question {n} is not an object.", "Each question has id, type, instructions and options."),
    "lj_question_id": ("The question id '{id}' is invalid or repeated.", "Use up to 40 letters, digits, dots, dashes or underscores, and each id once."),
    "lj_question_type": ("Question {id} has the type '{type}'.", "The types are choice and score."),
    "lj_instructions_empty": ("Question {id} has no instructions.", "Write what the judge is asked."),
    "lj_options_needed": ("Question {id} needs at least two options.", "A choice question lists its options as text."),
    "lj_too_many_options": ("Question {id} has too many options (the limit is {max}).", "Each option is read as one letter label."),
    "lj_option_empty": ("Option {n} is empty.", "Write the text of every option."),
    "lj_scale": ("Question {id} has an invalid scale.", "A score runs over single digits: min 0 or more, max 9 or less, max above min."),
    "lj_items_empty": ("There is nothing to judge.", "Give a list of contexts: text, or objects with id and context."),
    "lj_too_many_items": ("{n} items is too many (the limit is {max}).", "Judge fewer contexts per run."),
    "lj_context_empty": ("Item {n} has no context.", "Every item needs the text the questions are about."),
    "lj_item_ids": ("Two items share an id.", "Give each item its own id."),
    "lj_targets_empty": ("No model to ask was given.", "Pass a server model, or a Hugging Face target with kind hf, base_path and adapter_path."),
    "lj_hf_path": ("{field} must be the absolute path of a folder.", "Give the folder of the Hugging Face model."),
    "lj_hf_missing": ("There is no Hugging Face model in {path} (config.json is missing).", "Point base_path at the model folder."),
    "lj_adapter_missing": ("There is no adapter in {path} (adapter_config.json is missing).", "Point adapter_path at the LoRA folder."),
    "lj_server_only": ("{name} is not a running server.", "The logit judge needs a server that returns logprobs, or a Hugging Face folder."),
    "lj_too_many_requests": ("That would send {n} questions; the limit is {max}.", "Use fewer items or questions."),
    "lj_no_python": ("No Python with torch and transformers was found.", "Set logit.python to the python of the trainer environment."),
    "lj_server_unreachable": ("{name} did not answer ({error}).", "Check that the server is running."),
    "lj_server_error": ("{name} refused the request (HTTP {http}): {body}", "Check the model name and that the server supports /v1/chat/completions."),
    "lj_no_logprobs": ("{name} answered without logprobs.", "Its server ignores the logprobs request. Use llama.cpp server, vLLM or an Ollama that returns them, or a Hugging Face model."),
    "lj_labels_not_in_top": ("None of the labels ({labels}) is among the {top} most likely tokens of {name}.", "The model wants to write something else. Raise logit.top_logprobs or use a plainer model."),
    "lj_cancelled": ("The logit judge run was cancelled.", "Start it again when you want."),
    "lj_no_alternatives": ("{name} sent only the log-probability of the token it wrote, not the alternatives (top_logprobs).", "One token cannot give a distribution over the labels. Use a server that honours top_logprobs (llama.cpp server, vLLM, a recent Ollama) or a Hugging Face model."),
    "lj_worker_timeout": ("The model worker did not finish within {seconds} s and was stopped.", "Raise logit.hf_timeout_s or judge fewer items per run."),
    "lj_not_resumable": ("{id} is a logit-judge run; it is not continued like a suite run.", "Start it again with logit_judge_run (the form under Ejecutar, Logit judge)."),
    "lj_worker_failed": ("The model worker failed: {detail}", "Check the model folder and the trainer environment."),
    "lj_worker_exit": ("The model worker ended with code {exit_code} and no result.", "Check torch, transformers and peft in the trainer environment and the memory of the allowed GPUs."),
    "lj_no_run": ("No logit-judge run {id}.", "List them with logit_judge_list."),
    "lj_delete_running": ("The logit-judge run {id} is still working.", "Cancel it first (logit_judge_cancel), then delete it."),
    "ab_no_campaign": ("No agent-bench campaign {id}.", "List them with agentbench_list."),
    "ab_no_campaigns": ("No agent-bench campaign has been run yet.", "Start one with agentbench_start."),
    "ab_no_trial": ("No agent-bench trial {id}.", "Take the id from agentbench_cell."),
    "tn_no_duels": ("The tournament has no duels.", "Add lines to the setting tournament.duels: job prefix = rival | build label."),
    "tn_no_duel": ("No duel {ref}.", "Duels: {options}."),
    "tn_no_note": ("No tournament note {id}.", "Read them with tournament_table."),
    "tn_no_task": ("No results for these tasks: {tasks}.", "Copy the names from tournament_duel."),
    "tn_format": ("No report format {format}.", "Formats: {options}."),
    "tn_folder": ("{folder} is not a full path.", "Give an absolute folder or leave it empty."),
    "tn_picture": ("The picture of the report could not be drawn: {error}", "Export it as html, or set briefbench.browser_python to a Python with Playwright."),
    "ab_no_cell": ("Campaign {id} has no trials of harness '{harness}' on benchmark '{benchmark}'.", "Check the names in agentbench_result."),
    "ab_unknown_benchmark": ("Unknown benchmark '{ref}'.", "Use one of: {options}."),
    "ab_unknown_harness": ("No harness named {ref} in the setting agentbench.harnesses.", "Configured: {options}."),
    "ab_no_harness": ("No harness is configured for the agent bench.", "Add lines to the setting agentbench.harnesses: name = agent [options]."),
    "ab_no_model": ("The campaign needs a model and the address of the server that serves it.", "Pass model and base_url, or set agentbench.model and agentbench.base_url."),
    "ab_too_many": ("That campaign would run {n} trials; the limit is {max}.", "Choose fewer benchmarks or harnesses, or a smaller k."),
    "confirm_delete": ("Deleting {what} is permanent.", "Repeat the call with confirm=true if the user asked for it."),
    "confirm_discard": ("Discarding {what} removes its results from every statistic, ranking, route and comparison.",
                        "Repeat the call with confirm=true if the user asked for it; run_restore brings them back."),
    # suit evaluation
    "se_bad_path": ("The path '{path}' is not allowed.", "Use a relative path inside the deliverable folder, without '..' or a drive letter."),
    "se_schema_keyword": ("The schema uses '{keyword}', which this check does not support.", "Supported: type, enum, const, required, properties, additionalProperties, items, minimum, maximum, minLength, maxLength, pattern, minItems, maxItems."),
    "se_case_no_checks": ("Case {case} has no acceptance checks.", "Give at least one: file_exists, json_schema, numeric, regex or judge."),
    "se_check_kind": ("Check {n} of case {case} has an unknown kind.", "Use one of: {kinds}."),
    "se_check_dup": ("Case {case} has two checks with the id '{id}'.", "Give each check its own id."),
    "se_check_field": ("Check '{id}' of case {case} ({kind}) needs a valid {field}.", ""),
    "se_check_regex": ("The pattern of check '{id}' in case {case} is not valid: {error}", ""),
    "se_no_eval": ("No suit evaluation {id}.", "List them with pygmalion_suit_eval_list."),
    "se_no_case": ("The evaluation has no case '{case}'.", "Take the ids from pygmalion_suit_eval_get."),
    "se_bad_arm": ("Unknown arm '{arm}'.", "Use generic, current or candidate."),
    "se_no_cases": ("An evaluation needs at least one case.", ""),
    "se_case_dup": ("The case id '{id}' appears twice.", ""),
    "se_case_has_records": ("Case {case} already has results and cannot be removed.", "Delete the evaluation, or keep the case and mark it as used for building."),
    "se_build_unknown": ("candidate.built_from_cases names '{case}', which is not a case of this evaluation.", ""),
    "se_bad_suit": ("The suit id '{slug}' is not valid.", "Use 3 to 64 lower case letters, digits and hyphens, as in Darwin's Hoard."),
    "se_bad_deliverable": ("The deliverable folder '{path}' does not exist.", "Give the folder the arm produced, or only an answer text."),
    "se_nothing_scored": ("Nothing to export: no case outside the building set has a result.", "Run the cases that were not used to build the candidate, then export."),
    "se_export_url": ("'{url}' is not an http or https address.", "Set suiteval.darwin_url in the settings."),
    "se_export_failed": ("Darwin's Hoard did not accept the results: {reason}", "Export to a file instead and import it there with darwin_suit_import_eval."),
    # RAG pipeline bench
    "rb_no_set": ("No case set '{ref}'.", "List them with rag_sets."),
    "rb_set_name": ("A case set needs a name.", ""),
    "rb_doc_shape": ("Document {n} is not a text or an object with name and text.", "Pass documents as a list of objects with name and text, or give absolute paths."),
    "rb_doc_unreadable": ("The file {path} could not be read ({error}).", "Give text files (txt, md, csv, json, html)."),
    "rb_corpus_too_large": ("The documents are too many or too long (the limit is {docs} documents and {chars} characters).", "Use a smaller sample of the corpus."),
    "rb_no_corpus": ("The case set {name} has no documents.", "Add documents with rag_set_save, or evaluate a pipeline that has its own (faustus, http)."),
    "rb_no_case": ("No case {id}.", "Take the ids from rag_set_get."),
    "rb_case_state": ("'{state}' is not a state of a case.", "Use proposed, accepted or rejected."),
    "rb_case_question": ("A case needs a question.", ""),
    "rb_case_empty": ("An answerable case needs its reference passages or the expected answer.", "Give passages, expected, or answerable=false for a question the documents cannot answer."),
    "rb_passage_shape": ("Reference passage {n} needs a text, a document name or an id.", "Give its text (best), the name of its document or its id."),
    "rb_too_many_cases": ("A case set holds at most {max} cases.", "Remove cases or make another set."),
    "rb_no_cases": ("The case set {name} has no accepted case.", "Accept the proposed cases (rag_cases_review) or run with include_proposed."),
    "rb_setting": ("The value of {setting} is not valid.", "ks: up to 6 cut-offs between 1 and 50. Thresholds: between 0 and 1. parallel: 1 to 8."),
    "rb_judge_mode": ("Unknown way of judging '{mode}'.", "Use auto, logit, model or lexical."),
    "rb_judge_needs_model": ("Judging by {mode} needs a judge model.", "Pass judge, set judge.contestant, or use judge_mode lexical."),
    "rb_judge_unreadable": ("The judge {name} answered without scores.", "Try another judge model or judge_mode lexical."),
    "rb_model_server": ("{name} is not a running server.", "The bench does not load models: use a server model (models_list) or a spec with kind server, url and model."),
    "rb_model_failed": ("{name} did not answer: {error}", "Check that the server is running."),
    "rb_pipeline_shape": ("The pipeline must be an object.", "For example kind builtin, retriever bm25, top_k 3 and model set to a server model."),
    "rb_pipeline_option": ("'{value}' is not a valid {field}.", "Use one of: {options}."),
    "rb_pipeline_field": ("The pipeline field {field} is not valid.", ""),
    "rb_pipeline_needs_model": ("The {what} of this pipeline needs a model.", "Pass model (a running server), or use generator extractive."),
    "rb_pipeline_url": ("'{url}' is not an http or https address.", "Give the address of the pipeline."),
    "rb_pipeline_unreachable": ("The pipeline {name} did not answer ({error}).", "Check that it is running and the address is right."),
    "rb_pipeline_error": ("The pipeline {name} answered HTTP {http}: {detail}", "Try one question with rag_probe to see its reply."),
    "rb_pipeline_no_answer": ("The reply of {name} has no answer text.", "Set answer_path to where the answer is, or pass model to write the answer here from its passages."),
    "rb_no_run": ("No RAG run {id}.", "List them with rag_run_list."),
    "rb_no_result": ("Run {run} has no result for case {id}.", "Take the case ids from rag_run_result."),
    "rb_run_active": ("The run {id} is still working.", "Cancel it first (rag_run_cancel), then delete it."),
    "rb_run_not_finished": ("The run {id} has not finished.", "Wait for it (rag_run_status) before comparing."),
}

# ------------------------------------------------------------------------------------------------- texts: key -> sentence
TEXTS: dict[str, str] = {
    # where and how a model would run (plan, model detail, run cards)
    "where_server": "server {url}",
    "where_server_resident": "server {url} (resident)",
    "where_gpus": "GPU {gpus}",
    "where_wait": "would wait for room on the allowed GPUs",
    "where_cpu": "CPU (no GPU is free)",
    "where_cpu_forced": "CPU (chosen in the run)",
    "runs_on_own": "llama.cpp (own) on GPU {gpus}",
    "runs_on_cpu": "llama.cpp (own) on the CPU, {threads} threads",
    "runs_on_server": "llama-server {url}",
    "runs_on_ollama": "ollama {url}",
    "runs_on_ollama_loaded": "ollama {url} (loaded by Galton)",
    # notes and warnings of a plan or a run
    "note_vision_dropped": "{n} vision case(s) were not run: {name} has no vision",
    "note_resumed": "{n} cases already measured in the earlier run are not asked again",
    "warn_split": "split across GPUs {gpus} ({split})",
    "warn_cpu": "Measured on the CPU ({threads} threads), not on a GPU: its speed is not comparable with GPU numbers",
    "warn_ollama_gpu": "Ollama decides which GPU it loads the model on; the lease only reserves the memory",
    "warn_spill": "{pct} % of the model is in system RAM, not on the GPU (speeds are lower than a full GPU load)",
    "warn_lease_hub": "GPU lease hub not reachable; local check only: {detail}",
    "warn_will_fail": "{name} will fail: {problem}",
    # a request to a model
    "skip_context": "skipped: context ({needed} tokens needed, {available} available)",
    "chat_timeout": "timeout: no answer within {seconds} s",
    "chat_timeout_detail": "timeout: {detail}",
    "chat_connection": "connection error: {detail}",
    "chat_rejected": "the server kept rejecting the request",
    "chat_error": "{detail}",
    "internal_error": "internal error: {detail}",
    "note_reasoning_retry": "the server rejected the reasoning fields; retried without them",
    "note_tools_in_prompt_server": "tools_in_prompt: the server does not take the tools field; they were described in the prompt",
    "note_think_retry": "the model does not take the think option; retried without it",
    "note_tools_in_prompt_model": "tools_in_prompt: the model does not support tools; they were described in the prompt",
    "note_reasoning_budget_retry": "the answer was cut while the model was still reasoning; asked again with {tokens} more tokens",
    "warn_reasoning_budget": "This model reasons: {tokens} tokens are added to the answer budget of each case so that its thinking does not use up the answer",
    # runs
    "run_stopped": "Galton was stopped while this run was in progress.",
    "rc_interrupted": "interrupted",
    "run_all_failed": "Every model failed; the reason is on each model below.",
    "run_finished": "the run had already finished",
    "run_stopping_own": "stopping: the request in flight is dropped and the llama-server that Galton started is stopped",
    "run_stopping_shared": "stopping: the request in flight is dropped; the shared server at {urls} is not touched and keeps running",
    "run_stopping_none": "stopping: the request in flight is dropped",
    "run_stopping_both": "stopping: the request in flight is dropped and the llama-server that Galton started is stopped; the shared server at {urls} is not touched and keeps running",
    "warn_results_dropped": "{n} result(s) answered since the server was last checked were not stored",
    "run_discard_note": "Its results no longer count in any statistic, ranking, route, comparison or regression check; the run stays in the history. run_restore brings them back.",
    "run_restore_note": "Its results count again.",
    "run_not_discarded_note": "the run was not discarded",
    "judge_none": "no judge model is chosen (setting judge.contestant)",
    "judge_unavailable": "the judge {name} is not available",
    "judge_not_started": "the judge could not be started: {reason}",
    # comparisons
    "cmp_no_shared": "The two models share no checked case: run both on the same suites.",
    "cmp_few_cases": "Only {n} cases in common (fewer than {min}): the verdict is weak, measure more cases before deciding.",
    "cmp_disagree": "The pass/fail test and the score bootstrap disagree, so no difference is claimed.",
    "board_stale_left_out": "Results of {names} are for an older version of the file and were left out (pass include_stale to use them).",
    "board_truncated": "{name}: {n} of {total} results in {category} ({pct} %) ended with no answer because the token budget ran out: the budget was too small, so the score understates the model",
    "board_unequal_results": "{a} has {who_a} and {b} has {who_b} checked results in {label}.",
    # routes
    # harness bench
    "vb_plan_note": "The model writes {n} pages, each is rendered in a browser, and a jury that did not write them scores the frames. The jury is a model: its scores are a judgement, not a measurement.",
    "lj_low_mass": "{set}: {n} answer(s) put less than half of their probability on the option labels; the distribution is renormalised over the labels.",
    "vb_no_html": "The reply has no HTML document (it ended with: {finish}).",
    "vb_infra_abort": "{n} requests in a row got no answer; the server looks down.",
    "vb_session_failed": "The model could not be used: {error}",
    "vb_jury_unreadable": "The jury answered without scores twice.",
    "vb_identity_unverified": "The {who} server could not be confirmed to have served the same model all along ({state}).",
    "bk_plan_note": "Each of the {models} model(s) answers the {briefs} brief(s) once; pages are rendered in a browser, and a judge that did not write them scores them. Times, tokens and costs are measured per answer; the judge is a model, so its scores are a judgement.",
    "bk_no_html": "The reply has no HTML document (it ended with: {finish}).",
    "bk_no_text": "The reply is empty (it ended with: {finish}).",
    "bk_infra_abort": "{n} requests in a row got no answer; the server looks down.",
    "bk_session_failed": "The model could not be used: {error}",
    "bk_cli_failed": "The command-line agent failed: {error}",
    "bk_judge_unreadable": "The judge answered without scores twice.",
    "bk_libraries_missing": "The brief names the library {name} but no file for it was found in briefbench.libraries; the model is told to write what it needs by hand.",
    "bk_price_missing": "No price is set for {model}: its cost is left out (shown as unknown, not as zero).",
    "bk_identity_unverified": "The {who} server could not be confirmed to have served the same model all along ({state}).",
    "label_briefbench": "same brief: {models} model(s), {briefs} brief(s)",
    "wr_plan_note": "Each of the {models} model(s) rebuilds the {tasks} site(s) with up to {steps} tool calls each; then {cases} case(s) per model run on both sites. A case passes when its checks pass and every picture reaches the threshold of normalized SSIM.",
    "wr_reference_case_failed": "Cases that fail on the reference of {task} itself are left out: {cases}.",
    "wr_no_browser_note": "No Python with Playwright was found: set webrebuild.browser_python before starting.",
    "wr_no_index": "The model wrote no index.html: every case fails.",
    "label_webrebuild": "rebuild a site: {models} model(s), {tasks} site(s)",
    "label_videobench": "video bank: {model}, {n} brief(s)",
    "label_matrix": "harness matrix: {models} model(s), {harnesses} harness(es), {tasks} task(s)",
    "label_matrix_langs": "harness matrix: {models} model(s), {harnesses} harness(es), {tasks} task(s) in {langs}",
    "hb_session_failed": "the model could not be reached: {error}",
    "hb_infra_abort": "stopped after {n} consecutive server errors",
    "hb_run_cancelled": "cancelled before this trial ran",
    "label_watch": "watch: {name}",
    "label_continued": "{label} (continued)",
    "label_measure_new": "Measure what is new ({n})",
    "label_galton_run": "Run requested by another app ({n})",
    "measure_new_none": "Every enabled model already has results on {name} for its current version.",
    "model_removed_note": "It is back after the next refresh if it is still installed; use model_update enabled=false to keep it out of the way instead.",
    "row_not_object": "not an object",
    "row_bad_json": "not valid JSON ({detail})",
    "arena_no_pair_note": "No pair to compare: the arena needs two models with stored answers to the same case, and every pair so far has a vote.",
    "suite_removed_note": "Results already measured on its cases stay in the history of the runs.",
    "refresh_file_error": "{name}: {detail}",
    "excl_disabled": "disabled or no longer installed",
    "excl_adhoc": "evaluation-only model (keep it to route to it)",
    "excl_remote": "remote endpoint (routes.include_remote is off)",
    "excl_no_results": "no recent results on these suites",
    "excl_stale": "results are for another version of the model",
    "excl_too_few": "fewer checked cases than routes.min_cases",
    "excl_too_slow": "slower than routes.min_tok_s",
    "excl_too_big": "needs more memory than routes.max_vram_gb",
    # servers that are not chat models
    "not_chat_no_template": "This server has no chat template: it is not a chat model.",
    "not_chat_failed": "The server answered the chat probe with an error ({status}): it is not a chat model.",
    # models the watch gave up on
    "watch_gave_up": "The watch could not measure this model ({error}) and will not try again by itself until its file or server changes; run it yourself to try again.",
    # notes of the tools
    "case_no_checker": "This case has no checker: its answers are recorded (and usable in the arena) but it does not count towards any score.",
    "case_judge_pending": "This case is graded by the judge model (setting judge.contestant); until one is chosen its results stay pending.",
    "ifmt_no_judge_note": "No judge model is chosen (setting judge.contestant): {n} of these cases use it (style, context, and the glossary when its rule fails) and their results stay pending, not counted, until one is. The others are scored by rules.",
    "model_remote_note": "This is a remote endpoint: it will not be called until remote_ok is enabled (it can cost money and sends prompts off this computer).",
    "case_results_deleted": "{n} earlier result(s) of this case were deleted.",
    "case_results_old": "{n} earlier result(s) of this case measured the old version. Pass forget_results=true to delete them.",
    # problems with a case
    "prob_messages": "prompt.messages: must be a list of {{role, content}}",
    "prob_prompt_empty": "prompt: empty",
    "prob_weight_positive": "weight: must be positive",
    "prob_weight_number": "weight: must be a number",
    "prob_tools": "tools: must be a list of function definitions in the chat-completions tools format",
    "prob_checker_object": "{path}: must be an object with a `type`",
    "prob_checker_checks": "{path}: `{kind}` needs a non-empty `checks` list",
    "prob_checker_unknown": "{path}: unknown checker type '{kind}' (known: {options})",
    # suit evaluation
    "se_warn_excluded": "Cases used to build the candidate are left out of the score: {cases}.",
    "se_warn_tuned": "The candidate was run on cases it was built from ({cases}); those results are not counted.",
    "se_warn_no_build_cases": "No case is marked as used to build the candidate, so nothing shows that it was not tuned on the cases that judge it.",
    "se_warn_no_scored": "No case outside the building set has a result yet.",
    "se_warn_low_n": "Arm {arm} has only {n} scored case(s); its rates are weak.",
    "se_warn_pending": "Arm {arm} has {n} case(s) waiting for a judge verdict; they are not counted.",
    # suit evaluation: the decision between two arms
    "arm_generic": "the generic tools",
    "arm_current": "the current suit",
    "arm_candidate": "the candidate improvement",
    "sv_insufficient": "Only {n} case(s) compare {a} with {b}; at least {min} are needed to decide.",
    "sv_success_better": "More accepted deliverables with {a} than with {b}: better in {wins}, worse in {losses} of {n} cases.",
    "sv_success_worse": "Fewer accepted deliverables with {a} than with {b}: better in {wins}, worse in {losses} of {n} cases.",
    "sv_success_mixed": "Accepted deliverables improve in {wins} and regress in {losses} of {n} cases with {a} against {b}; it is not an equal result.",
    "sv_success_same": "The same accepted deliverables with {a} and with {b} ({n} cases); the human measures decide.",
    "sv_better_correction_minutes": "Correction: {diff} fewer minutes per case with {a} than with {b} ({n} cases).",
    "sv_worse_correction_minutes": "Correction: {diff} more minutes per case with {a} than with {b} ({n} cases).",
    "sv_better_defects": "Defects: {diff} fewer per case with {a} than with {b} ({n} cases).",
    "sv_worse_defects": "Defects: {diff} more per case with {a} than with {b} ({n} cases).",
    "sv_better_time_s": "Time: {diff} s less per case with {a} than with {b} ({n} cases).",
    "sv_worse_time_s": "Time: {diff} s more per case with {a} than with {b} ({n} cases).",
    "sv_tradeoff": "Better in one human measure and worse in another: a person has to weigh it.",
    "sv_no_difference": "No difference a person would notice in deliverables, correction minutes, defects or time.",
    "sv_tokens_only": "Only the tokens differ ({diff} per case); tokens alone never decide.",
    "sv_tokens_note": "Tokens: {diff} per case; reported, not used to decide.",
    "sv_weak": "With {n} cases the sign test gives p = {p}; treat the decision as provisional.",
    # RAG pipeline bench
    "rb_warn_judge_fallback": "The judge server could not be read the first way asked; the rest of the run was judged by {mode}.",
    "rb_warn_lexical": "{n} answer(s) were judged by word overlap, without a model: it does not see paraphrases, so faithfulness and coverage are rough.",
    "rb_warn_self_judged": "{name} wrote the answers and judged them: its scores of its own answers deserve less trust.",
    "rb_warn_untraced": "{n} case(s) came back without passages: their failures cannot be split by piece.",
    "rb_warn_few_cases": "Only {n} case(s): the rates are weak.",
}

# ------------------------------------------------------------------------------------------------- notices: kind -> (title, body)
NOTICES: dict[str, tuple[str, str]] = {
    "new_model": ("New model: {name}", "Measure it to see where it fits."),
    "changed_model": ("{name} changed", "The model file is different from the one that was measured: earlier results are stale."),
    "regression": ("{name} got worse", "On {n} shared cases it scores {diff} lower than before the model changed (p = {p})."),
    "improvement": ("{name} improved", "On {n} shared cases it scores {diff} higher than before the model changed."),
    "run_failed": ("Run failed: {label}", "{error}"),
    "not_served": ("{name} is not served now", "The server at {url} serves {model}. Refresh the models; this entry keeps its history and comes back when the server serves it again."),
}


def fields_of(template: str) -> set[str]:
    """The placeholder names of a template (``{{`` is a literal brace)."""
    return set(re.findall(r"(?<!\{)\{([a-z_][a-z0-9_]*)\}", template.replace("{{", "\0\0")))


def fill(template: str, params: dict[str, Any]) -> str:
    """``template`` with ``params`` filled in; a missing parameter leaves its placeholder, so a message is never lost to a typo."""
    class _Safe(dict):
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    return template.format_map(_Safe(params))


def scalar(value: Any) -> Any:
    """A parameter value the client can print: numbers and text stay, lists are joined, everything else becomes text."""
    if isinstance(value, bool) or value is None:
        return "" if value is None else str(value).lower()
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(scalar(v)) for v in value)
    return str(value)


class CodedText(str):
    """An English sentence that remembers its ``key`` and ``params``: it behaves as a ``str`` everywhere, and ``item()`` gives the wire form."""

    key: str
    params: dict[str, Any]

    def __new__(cls, text: str, key: str = "", params: Optional[dict[str, Any]] = None) -> "CodedText":
        obj = super().__new__(cls, text)
        obj.key = key
        obj.params = dict(params or {})
        return obj

    def item(self) -> dict[str, Any]:
        return {"key": self.key, "params": {k: wire(v) for k, v in self.params.items()}, "text": str(self)}


def text(key: str, **params: Any) -> CodedText:
    """The coded sentence ``TEXTS[key]`` filled in with ``params``."""
    template = TEXTS[key]
    clean = {k: scalar(v) for k, v in params.items()}
    return CodedText(fill(template, clean), key, clean)


def item(value: Any) -> dict[str, Any]:
    """The wire form of a message that may be a ``CodedText``, a plain string (a legacy row, free text) or already an item."""
    if isinstance(value, CodedText) and value.key:
        return value.item()
    if isinstance(value, dict) and "text" in value:
        return {"key": value.get("key", ""), "params": value.get("params", {}), "text": str(value["text"])}
    return {"key": "", "params": {}, "text": str(value)}


def items(values: Iterable[Any]) -> list[dict[str, Any]]:
    return [item(v) for v in values]


def error_item(code: str, key: str, **params: Any) -> dict[str, Any]:
    """The wire form of an error from the catalogue: ``{key, params, text, hint}``."""
    message, hint = ERRORS[key]
    clean = {k: scalar(v) for k, v in params.items()}
    return {"code": code, "key": key, "params": clean, "text": fill(message, clean), "hint": fill(hint, clean)}


def hint_of(value: Any) -> str:
    """The hint that goes with a coded error message (what to do about it), or an empty string."""
    key = getattr(value, "key", "")
    if key in ERRORS:
        return fill(ERRORS[key][1], getattr(value, "params", {}))
    return ""


def notice_text(kind: str, params: dict[str, Any]) -> tuple[str, str]:
    """The English title and body of a notice."""
    title, body = NOTICES.get(kind, (kind, ""))
    clean = {k: scalar(v) for k, v in params.items()}
    return fill(title, clean), fill(body, clean)


# ------------------------------------------------------------------------------------------------- recognising stored sentences
# A run keeps its sentences as plain English text (what an assistant reads). To show them in the language of the UI they are matched back to
# the catalogue: every template becomes an anchored pattern whose placeholders take the parameter values. Rows written before the keys
# existed are recognised the same way.
GENERIC = {"chat_error"}  # a template that is only a placeholder would match anything
MIN_LETTERS = 3  # letters of fixed text a template needs before it is used to recognise a stored sentence


def _letters(key: str) -> int:
    template = TEXTS.get(key) or ERRORS.get(key, ("",))[0]
    fixed = re.sub(r"\{[a-z_][a-z0-9_]*\}", "", template)
    return sum(ch.isalpha() for ch in fixed)


def _pattern(template: str) -> tuple["re.Pattern[str]", tuple[str, ...], int]:
    pieces: list[str] = []
    names: list[str] = []
    literal = 0
    for part in re.split(r"(\{\{|\}\}|\{[a-z_][a-z0-9_]*\})", template):
        if part in ("{{", "}}"):
            pieces.append(re.escape(part[0]))
            literal += 1
        elif part.startswith("{") and part.endswith("}"):
            names.append(part[1:-1])
            pieces.append(f"(?P<p{len(names) - 1}>.+?)")
        elif part:
            pieces.append(re.escape(part))
            literal += len(part)
    return re.compile("^" + "".join(pieces) + "$", re.DOTALL), tuple(names), literal


_PATTERNS: list[tuple["re.Pattern[str]", str, tuple[str, ...]]] = []


def _patterns() -> list[tuple["re.Pattern[str]", str, tuple[str, ...]]]:
    if not _PATTERNS:
        found = []
        for key, template in TEXTS.items():
            if key not in GENERIC:
                found.append((*_pattern(template), key))
        for key, (template, _hint) in ERRORS.items():
            found.append((*_pattern(template), key))
        # a template whose fixed text has no words ("{name}: {detail}") would claim any short sentence
        found = [f for f in found if _letters(f[3]) >= MIN_LETTERS]
        found.sort(key=lambda f: -f[2])
        _PATTERNS.extend((rx, key, names) for rx, names, _literal, key in found)
    return _PATTERNS


def recognise(value: Any, prefix: str = "") -> Any:
    """``value`` as a ``CodedText`` when it is a sentence of the catalogue (a stored run keeps plain text), otherwise unchanged.

    ``prefix`` limits the keys that may match (a run label is free text written by a person or another app: only ``label_*`` keys apply)."""
    if not isinstance(value, str) or isinstance(value, CodedText) or len(value) < 6:
        return value
    for rx, key, names in _patterns():
        if prefix and not key.startswith(prefix):
            continue
        found = rx.match(value)
        if found:
            return CodedText(value, key, {name: _number(found.group(f"p{i}")) for i, name in enumerate(names)})
    return value


def recognise_all(values: Iterable[Any]) -> list[Any]:
    return [recognise(v) for v in values]


def notice_params(kind: str, title: str, body: str) -> dict[str, Any]:
    """The parameters of a notice stored before notices had them, read back from its English title and body."""
    out: dict[str, Any] = {}
    spec = NOTICES.get(kind)
    if spec is None:
        return out
    for template, source in zip(spec, (title, body)):
        if not fields_of(template):
            continue
        rx, names, _literal = _pattern(template)
        found = rx.match(source or "")
        if found:
            out.update({name: _number(found.group(f"p{i}")) for i, name in enumerate(names)})
    return out


def _number(value: str) -> Any:
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def wire(value: Any) -> Any:
    """``value`` as the bundled UI receives it: every ``CodedText`` becomes ``{key, params, text}`` so the client can translate it. The REST agent
    route and MCP never go through this: assistants get the plain English sentences."""
    if isinstance(value, CodedText):
        return value.item() if value.key else str(value)
    if isinstance(value, dict):
        return {k: wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(v) for v in value]
    return value
