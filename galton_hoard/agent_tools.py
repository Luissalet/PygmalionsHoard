"""Tools exposed to the assistant. One catalogue drives /api/agent/*, the web UI (/api/ui/call) and mcp_server.py.

Results are capped for the assistant's context (``cap_result``); the web UI shares the handlers but is not capped (``uncapped``).
Everything a model wrote, and every imported file, is untrusted data: tools return it as data and never act on it."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import contextvars
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

from pydantic import BaseModel, Field

from . import ifmtbench, importer, placement, procedure_pairs, suites as suite_lib
from .agent_instructions import AGENT_INSTRUCTIONS
from .arena import VOTES
from .errors import GaltonError
from .hoard_link.agentkit import MAX_RESULT_BYTES, Empty, Tool, ann, cap_result, tool_catalog as _catalog, uncapped as shared_uncapped
from .hoard_link.agentkit import call_tool as _call_tool
from .messages import text as coded
from .routes import TASKS
from .runner import RUN_DEFAULTS
from .services import Services
from .store import LIVE, OUTPUT_CAP
from .hoard_link import fam_refs, fam_workspace
from .suites import CATEGORIES
from .verdicts.metrics import brief as brief_verdicts
from .watch import SMOKE_SUITE

#: The longest a tool may keep the bridge waiting: ``wait_s`` allows up to 600 s (a run keeps going after the wait), the judge phase is awaited for up to 600 s; the bridge is told so
#: through the catalogue (``x-timeout-s``) and waits this long for them (the shared bridge stretches only to ``waiting.MAX_WAIT_S`` + 30 s by itself).
BRIDGE_WAIT_S = 660.0


def _d(first: str, detail: str = "", synonyms: str = "") -> str:
    """Description: first line (what it does, EN + ES keywords, <= 110 chars), details, then the «Sinónimos» line."""
    assert len(first) <= 110, first
    parts = [first]
    if detail:
        parts.append(detail)
    if synonyms:
        parts.append("Sinónimos: " + synonyms)
    return "\n".join(parts)


_UI: contextvars.ContextVar[bool] = contextvars.ContextVar("galton_ui", default=False)
_CALLER: contextvars.ContextVar[str] = contextvars.ContextVar("galton_caller", default="")


@contextlib.contextmanager
def uncapped():
    """The web UI shares the tool handlers but is not bound by the assistant's context budget (the shared ``uncapped``), and what it starts was
    asked for by the person, not by an assistant (``_source``)."""
    token = _UI.set(True)
    try:
        with shared_uncapped():
            yield
    finally:
        _UI.reset(token)


@contextlib.contextmanager
def caller_name(name: str):
    token = _CALLER.set(name or "")
    try:
        yield
    finally:
        _CALLER.reset(token)


def _confirm(confirm: bool, what: str) -> None:
    if not confirm:
        raise GaltonError("confirm_required", "confirm_delete", what=what)


def _confirm_discard(confirm: bool, what: str) -> None:
    if not confirm:
        raise GaltonError("confirm_required", "confirm_discard", what=what)


def _from_ui() -> bool:
    return _UI.get()


def _source() -> str:
    return "user" if _UI.get() else "assistant"


# ================================================================================ argument models
class ModelRef(BaseModel):
    model: str = Field(..., min_length=1, max_length=300, description="Model id (c_…), name or any alias.")


class ModelsListArgs(BaseModel):
    text: str = Field("", max_length=80, description="Matches name, family, quantisation, provider or alias.")
    kind: Literal["", "server", "gguf"] = ""
    enabled: Optional[bool] = None
    vision: Optional[bool] = None
    measured: Literal["any", "never", "stale", "fresh"] = Field("any", description="never: no results; stale: the file changed since it was measured; fresh: measured at its current version.")
    include_missing: bool = Field(False, description="Also list models that are no longer installed.")
    include_adhoc: bool = Field(False, description="Also list evaluation-only entries created from specs.")
    limit: int = Field(100, ge=1, le=500)


class ModelAddArgs(BaseModel):
    url: str = Field("", max_length=500, description="Base URL of a running server (llama-server style or Ollama), e.g. http://127.0.0.1:8081.")
    model: str = Field("", max_length=300, description="Model name on that server (needed when the server offers several).")
    api: Literal["", "chat", "ollama"] = Field("", description="chat: llama-server and other chat-completions servers. Empty: detected.")
    path: str = Field("", max_length=1000, description="Absolute path of a .gguf file Galton will run itself with llama-server (instead of url).")
    mmproj: str = Field("", max_length=1000, description="Absolute path of the vision projector for that file.")
    name: str = Field("", max_length=120)
    remote_ok: bool = Field(False, description="Remote endpoints cost money and send prompts off this computer: true only if the user explicitly said so.")


class ModelUpdateArgs(BaseModel):
    model: str = Field(..., min_length=1, max_length=300)
    enabled: Optional[bool] = None
    name: Optional[str] = Field(None, max_length=120)
    aliases: Optional[list[str]] = Field(None, description="Replace the list of aliases.")
    add_aliases: Optional[list[str]] = Field(None, description="Names to add: every name other apps see this model under.")
    remote_ok: Optional[bool] = Field(None, description="Allow measuring a remote endpoint (cost warning: only if the user asked).")
    vision: Optional[bool] = None
    mmproj: Optional[str] = Field(None, max_length=1000, description="Absolute path of the vision projector ('' clears it).")


class ModelRemoveArgs(BaseModel):
    model: str = Field(..., min_length=1, max_length=300)
    confirm: bool = False


class SuitesListArgs(BaseModel):
    category: str = Field("", max_length=30, description=f"One of {', '.join(CATEGORIES)}.")
    builtin: Optional[bool] = Field(None, description="true: only the built-in suites; false: only yours.")


class SuiteGetArgs(BaseModel):
    suite: str = Field(..., min_length=1, max_length=200, description="Suite id (s_…) or name.")
    include_cases: bool = True
    limit: int = Field(200, ge=1, le=1000)
    offset: int = Field(0, ge=0)


class CaseFields(BaseModel):
    title: str = Field("", max_length=160, description="Empty: taken from the prompt.")
    prompt: str = Field("", max_length=100_000, description="What the model is asked.")
    messages: Optional[list[dict[str, Any]]] = Field(None, description="A whole conversation [{role, content}] instead of prompt.")
    system: str = Field("", max_length=20_000)
    expected: str = Field("", max_length=20_000, description="The right answer. Without a checker: a number is compared as a number, text must be contained in the answer.")
    checker: Optional[Union[dict[str, Any], str]] = Field(None, description="A checker object ({type: exact|contains|regex|choice|number|math_equiv|json|tool_call|python_tests|constraints|"
                                                                           "needle|citations|judge|family|none|all|any, ...}) or a shorthand: exact:Madrid, contains:uno|dos, any:a|b, number:42, "
                                                                           "choice:B, regex:^\\d+$, math:x**2, judge:rubric, none.")
    weight: float = Field(1.0, gt=0, le=100)
    tags: list[str] = Field(default_factory=list)
    notes: str = Field("", max_length=4000)
    tools: list[dict[str, Any]] = Field(default_factory=list, description="Function definitions (chat-completions tools format) offered to the model (for tool_call cases).")
    max_tokens: Optional[int] = Field(None, ge=16, le=65_536)
    min_context: Optional[int] = Field(None, ge=0, le=1_048_576, description="Skip models whose context is smaller.")
    image_paths: list[str] = Field(default_factory=list, description="Absolute paths of images to attach (PNG, JPEG, WebP, GIF): the case then needs a vision model.")


class SuiteCreateArgs(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field("", max_length=1000)
    category: str = Field("custom", max_length=30, description=f"One of {', '.join(CATEGORIES)}. 'custom' suites never feed the routing table.")
    max_tokens: int = Field(512, ge=16, le=65_536, description="Default answer length for its cases.")
    cases: list[CaseFields] = Field(default_factory=list, max_length=500)


class SuiteUpdateArgs(BaseModel):
    suite: str = Field(..., min_length=1, max_length=200)
    name: Optional[str] = Field(None, max_length=120)
    description: Optional[str] = Field(None, max_length=1000)
    category: Optional[str] = Field(None, max_length=30)
    max_tokens: Optional[int] = Field(None, ge=16, le=65_536)


class SuiteDuplicateArgs(BaseModel):
    suite: str = Field(..., min_length=1, max_length=200)
    name: str = Field("", max_length=120, description="Default: «<name> (copia)».")


class SuiteRemoveArgs(BaseModel):
    suite: str = Field(..., min_length=1, max_length=200)
    confirm: bool = False


class CaseAddArgs(CaseFields):
    suite: str = Field(..., min_length=1, max_length=200, description="One of your suites (built-in suites are read-only: duplicate them first).")


class CaseUpdateArgs(BaseModel):
    case: str = Field(..., min_length=1, max_length=60, description="Case id (k_…).")
    title: Optional[str] = Field(None, max_length=160)
    prompt: Optional[str] = Field(None, max_length=100_000)
    messages: Optional[list[dict[str, Any]]] = None
    system: Optional[str] = Field(None, max_length=20_000)
    expected: Optional[str] = Field(None, max_length=20_000)
    checker: Optional[Union[dict[str, Any], str]] = None
    weight: Optional[float] = Field(None, gt=0, le=100)
    tags: Optional[list[str]] = None
    notes: Optional[str] = Field(None, max_length=4000)
    tools: Optional[list[dict[str, Any]]] = None
    max_tokens: Optional[int] = Field(None, ge=16, le=65_536)
    min_context: Optional[int] = Field(None, ge=0, le=1_048_576)
    image_paths: Optional[list[str]] = None
    forget_results: bool = Field(False, description="Delete the earlier results of this case when its prompt or checker changed (they measured the old version).")


class CaseRemoveArgs(BaseModel):
    case: str = Field(..., min_length=1, max_length=60)
    confirm: bool = False


class CaseGetArgs(BaseModel):
    case: str = Field(..., min_length=1, max_length=60)


class CasesImportArgs(BaseModel):
    suite: str = Field(..., min_length=1, max_length=200, description="One of your suites.")
    text: str = Field("", max_length=2_000_000, description="JSONL (one object per line) or CSV with a header row. Columns: prompt (required), title, system, expected, checker, weight, tags, notes.")
    path: str = Field("", max_length=1000, description="Absolute path of a .jsonl, .json or .csv file instead of text.")
    format: Literal["auto", "jsonl", "csv"] = "auto"
    default_checker: Optional[Union[dict[str, Any], str]] = Field(None, description="Used for rows without checker and without expected answer.")


class BenchmarkImportArgs(BaseModel):
    source: Literal["ifmtbench"] = Field("ifmtbench", description="ifmtbench: instruction-following translation (glossary, style, context, layout, structured data, code and tags), CC BY 4.0 data.")
    name: str = Field("", max_length=120, description="Name of the new suite (default IFMTBench). It must not exist yet.")
    per_type: int = Field(ifmtbench.DEFAULT_PER_TYPE, ge=0, le=2000, description="Cases taken from each single-constraint type (6 types). 0: none. The whole file holds up to 1,644 per type.")
    multi: int = Field(ifmtbench.DEFAULT_MULTI, ge=0, le=2838, description="Cases taken from the multi-constraint file, spread evenly over its 5 combinations. 0: none.")
    seed: int = Field(ifmtbench.DEFAULT_SEED, ge=0, le=2_147_483_647, description="Fixes the sample: the same seed and sizes give the same cases.")
    category: str = Field("custom", max_length=30, description=f"One of {', '.join(CATEGORIES)}. 'custom' keeps the suite out of the routing table; 'translation' lets it feed the translation route.")
    refresh: bool = Field(False, description="Download the data again even if the verified copy is on disk.")
    keep_unsatisfiable: bool = Field(False, description="Also sample items whose own reference translation fails their rule checks (about 3 in 10 of the multi-constraint structured-data ones: Markdown that is not a table). Off: they are left out and counted.")


class CaseTryArgs(BaseModel):
    model: Union[str, dict[str, Any]] = Field(..., description="A model id/name, or a spec {kind: gguf|ollama|server, ...}.")
    case: str = Field("", max_length=60, description="A saved case id (k_…). Or describe a draft with prompt and checker/expected below.")
    prompt: str = Field("", max_length=100_000)
    system: str = Field("", max_length=20_000)
    expected: str = Field("", max_length=20_000)
    checker: Optional[Union[dict[str, Any], str]] = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict, description=f"Run settings: {', '.join(RUN_DEFAULTS)}.")


class RunSpec(BaseModel):
    suites: list[str] = Field(..., min_length=1, max_length=40, description="Suite ids, slugs or names; ['all'] means every suite but the quick one.")
    contestants: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=40, description="Model ids or names, or specs: {kind: 'gguf', path: 'D:\\\\m\\\\x.gguf', mmproj?}, "
                                                                                                          "{kind: 'ollama', model: 'qwen3:8b'}, {kind: 'server', url: 'http://127.0.0.1:8081', model: '…'}.")
    settings: dict[str, Any] = Field(default_factory=dict, description=f"Run settings: {', '.join(RUN_DEFAULTS)}. effort is off|low|medium|high|max. device is auto|gpu|cpu: auto runs a small GGUF (file up to runner.cpu_max_gb) on the CPU when no allowed GPU is free, gpu never does, cpu always does. A model that reasons gets runner.reasoning_tokens more tokens than the answer budget, unless effort is off. load_local=false makes the run refuse to start llama-server or load a model into Ollama (it only uses what is already served).")


class RunStartArgs(RunSpec):
    label: str = Field("", max_length=120)
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the run to finish before answering (0: return at once with the run id).")


class RunRef(BaseModel):
    run: str = Field("", max_length=60, description="Run id (r_…). Empty: the running one, else the latest.")


class RunDiscardArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60, description="Run id (r_…) of a run that has finished, failed or been cancelled.")
    reason: str = Field(..., min_length=3, max_length=500, description="Why its results cannot be trusted (for example: the model behind a shared server changed during the run). Shown on the run.")
    confirm: bool = False


class RunRestoreArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60, description="Run id (r_…) of a discarded run.")


class RunResumeArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60, description="Run id (r_…) of a run that failed (for example because Galton was restarted) or was cancelled, and was not discarded.")


class RunsListArgs(BaseModel):
    state: Literal["", "queued", "waiting_gpu", "waiting_server", "running", "done", "failed", "cancelled"] = ""
    limit: int = Field(20, ge=1, le=200)


class RunResultsArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id. Empty: the latest.")
    model: str = Field("", max_length=300)
    suite: str = Field("", max_length=200)
    case: str = Field("", max_length=60)
    only_failed: bool = False
    only_passed: bool = False
    include_output: bool = Field(True, description="Include the model's answer (shortened for the assistant).")
    limit: int = Field(40, ge=1, le=500)
    offset: int = Field(0, ge=0)


class RunResultsExportArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60, description="Explicit saved run id.")
    model: str = Field("", max_length=300, description="Model id or name; empty selects every model.")
    only_failed: bool = Field(False, description="Match the run page: not passed and not skipped, including pending/unavailable.")


class RunRegressionSuiteArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60, description="Saved evaluation run id.")
    model: str = Field("", description="Contestant id from that run; empty uses every contestant.")
    name: str = Field("", max_length=120, description="Name for the new regression suite.")


class RunReportArgs(RunRef):
    project: str = Field(..., min_length=1, description="Atlas project id to receive the report.")
    lang: Literal["es", "en"] = Field("es", description="Language of the report headings.")


class MeasureNewArgs(BaseModel):
    suite: str = Field(SMOKE_SUITE, max_length=200, description="Suite to measure with (default: the quick one).")
    include_stale: bool = Field(True, description="Also re-measure models whose file changed.")


class GaltonRunArgs(BaseModel):
    models: list[str] = Field(..., min_length=1, max_length=40, description="Model names or ids (an Ollama tag, a GGUF file name, an id from models_list). A name not seen yet triggers one rediscovery.")
    suites: list[str] = Field(default_factory=list, max_length=40, description="Suites to run (default: the quick one).")
    label: str = Field("", max_length=120)
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the run to finish before answering (0: return at once).")


class LeaderboardArgs(BaseModel):
    category: str = Field("", max_length=30, description=f"A task ({', '.join(TASKS)}) or a suite category ({', '.join(CATEGORIES)}). Empty: everything.")
    suite: str = Field("", max_length=200, description="One suite instead of a category.")
    days: int = Field(0, ge=0, le=3650, description="Only results of the last N days (0: all).")
    include_stale: bool = False
    include_disabled: bool = False
    limit: int = Field(30, ge=1, le=200)


class CompareArgs(BaseModel):
    a: str = Field(..., min_length=1, max_length=300, description="First model (id, name or alias).")
    b: str = Field(..., min_length=1, max_length=300, description="Second model.")
    category: str = Field("", max_length=30)
    suite: str = Field("", max_length=200)
    include_stale: bool = False
    max_cases: int = Field(40, ge=0, le=300, description="How many of the most different cases to list.")


class GatesCorrelationArgs(BaseModel):
    runs: list[str] = Field(default_factory=list, max_length=50, description="Run ids to analyse together (they should share cases). Empty: every run that still counts.")
    category: str = Field("", max_length=30, description=f"A task ({', '.join(TASKS)}) or a suite category ({', '.join(CATEGORIES)}). Empty: everything.")
    suite: str = Field("", max_length=200, description="One suite instead of a category.")
    include_stale: bool = False
    min_samples: int = Field(20, ge=2, le=1000, description="Answers a pair of gates must share before any conclusion is drawn about it.")
    strong_phi: float = Field(0.7, gt=0, le=1, description="phi from which two gates count as carrying the same signal (the interval must also stay above 0.5).")
    resamples: int = Field(1000, ge=100, le=5000, description="Bootstrap resamples for the intervals.")


class RecommendArgs(BaseModel):
    task: str = Field(..., min_length=3, max_length=500, description="What the model will be used for, in plain words (any language).")
    category: str = Field("", max_length=30, description=f"Force a task category: {', '.join(TASKS)}.")


class RoutesPublishArgs(BaseModel):
    note: str = Field("", max_length=300)


class ArenaNextArgs(BaseModel):
    category: str = Field("", max_length=30)


class ArenaVoteArgs(BaseModel):
    pair: str = Field(..., min_length=1, max_length=60, description="Pair id from arena_next.")
    vote: Literal["a", "b", "tie", "both_bad"]


class ArenaRatingsArgs(BaseModel):
    category: str = Field("", max_length=30)


class SettingsSetArgs(BaseModel):
    values: dict[str, Any] = Field(..., description="Setting key -> value. See settings_get for the keys and types.")
    merge: bool = Field(False, description="For object settings (routes.policy): change only the fields given and keep the others as they are now. Without it the fields not given go back to their defaults.")
    confirm_reserved: bool = Field(False, description="Needed to allow a GPU that is reserved for the owner of this computer: only if the user explicitly said so.")


class NoticesArgs(BaseModel):
    unseen: bool = False
    kind: str = Field("", max_length=30, description="regression, improvement, new_model, changed_model, run_failed…")
    limit: int = Field(30, ge=1, le=300)
    mark_seen: bool = Field(False, description="Mark the listed notices as seen.")


# ================================================================================ helpers
def _model(svc: Services, ref: str) -> dict[str, Any]:
    c = svc.store.find_contestant(ref)
    if c is None:
        raise GaltonError("not_found", "no_model_refresh", ref=ref)
    return c


def _slim_model(card: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "name", "kind", "provider", "family", "params_b", "quant", "context", "vision", "enabled", "missing", "remote", "remote_ok", "adhoc", "source", "up", "resident",
            "measured_n", "last_measured_ts", "stale", "never_measured", "memory_gb", "fits_one_16gb", "demo", "same_weights", "not_chat", "not_served", "network", "watch_gave_up")
    return {k: card.get(k) for k in keys}


def _merge_prompt(given: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    prompt = dict(old)
    if given.get("messages"):
        prompt["messages"] = given["messages"]
        if "prompt" in given:
            prompt["text"] = given["prompt"]
    elif "prompt" in given and (given["prompt"] or not old):
        prompt = {"text": given["prompt"], **({"system": old["system"]} if old.get("system") else {})}
    if "system" in given:
        if given["system"]:
            prompt["system"] = given["system"]
        else:
            prompt.pop("system", None)
    return suite_lib.normalise_prompt(prompt)


def _build_case(svc: Services, a: Union[CaseFields, CaseUpdateArgs], base: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The stored shape of a case from the loose fields an assistant gives. With ``base`` (an update) only the fields that were given change."""
    given = a.model_dump(exclude_none=True) if base else a.model_dump()
    old = base or {}
    row: dict[str, Any] = {"title": given.get("title", old.get("title", "")), "prompt": _merge_prompt(given, old.get("prompt") or {}), "weight": given.get("weight", old.get("weight", 1.0)),
                           "tags": given.get("tags", old.get("tags", [])), "notes": given.get("notes", old.get("notes", "")), "tools": given.get("tools", old.get("tools", []))}
    if given.get("checker") is not None:
        row["checker"], row["expected"] = given["checker"], given.get("expected", old.get("reference", ""))
    elif "expected" in given or not base:
        row["expected"] = given.get("expected", "")
        hand_made = base and old["checker"].get("type") != "none" and old["checker"] != importer.derive_checker(old.get("reference", ""))
        if hand_made:
            row["checker"] = old["checker"]        # a new reference answer does not replace a hand-made checker
    else:
        row["checker"], row["expected"] = old["checker"], old.get("reference", "")
    case = importer.row_to_case(row)
    for key in ("max_tokens", "min_context"):
        if given.get(key) is not None:
            case[key] = int(given[key])
        elif old.get(key):
            case[key] = old[key]
    case["images"] = [svc.attach_image(p) for p in given["image_paths"]] if "image_paths" in given else list(old.get("images") or [])
    problems = suite_lib.validate_case(case)
    if problems:
        raise GaltonError("invalid", "case_invalid", problems="; ".join(problems), problem_items=list(problems))
    return case


def _store_case(svc: Services, suite_id: str, case: dict[str, Any], source: str) -> dict[str, Any]:
    fields = {k: case[k] for k in ("title", "prompt", "checker", "weight", "tags", "tools", "images", "reference", "notes") if k in case}
    return svc.store.create_case(suite_id=suite_id, position=svc.store.next_case_position(suite_id), source=source, max_tokens=case.get("max_tokens"),
                                 min_context=case.get("min_context") or 0, **fields)


def _case_warnings(case: dict[str, Any]) -> list[str]:
    notes = []
    if case["checker"].get("type") == "none":
        notes.append(coded("case_no_checker"))
    if case["checker"].get("type") == "judge":
        notes.append(coded("case_judge_pending"))
    return notes


# ================================================================================ handlers
def run_overview(svc: Services, _: Empty) -> dict[str, Any]:
    return cap_result(svc.overview())


def run_status_all(svc: Services, _: Empty) -> dict[str, Any]:
    return cap_result({**svc.status(), "settings": svc.settings.all()})


def run_models_list(svc: Services, a: ModelsListArgs) -> dict[str, Any]:
    rows = svc.store.contestants(kind=a.kind, enabled=a.enabled, text=a.text, include_missing=a.include_missing, include_adhoc=a.include_adhoc)
    if a.vision is not None:
        rows = [c for c in rows if c["vision"] == a.vision]
    cards = svc.contestant_cards(rows)
    if a.measured == "never":
        cards = [c for c in cards if c["never_measured"]]
    elif a.measured == "stale":
        cards = [c for c in cards if c["stale"]]
    elif a.measured == "fresh":
        cards = [c for c in cards if not c["never_measured"] and not c["stale"]]
    total = len(cards)
    cards = cards[: a.limit]
    return cap_result({"models": cards if _from_ui() else [_slim_model(c) for c in cards], "count": len(cards), "total": total})


def run_models_refresh(svc: Services, _: Empty) -> dict[str, Any]:
    summary = svc.scheduler.run_now("refresh", timeout=120)
    if not isinstance(summary, dict) or "new" not in summary:
        return summary if isinstance(summary, dict) else {"result": summary}
    names = lambda ids: [svc.store.contestant(i)["name"] for i in ids if svc.store.find_contestant(i)]  # noqa: E731
    return {"new": names(summary["new"]), "changed": names(summary["changed"]), "missing": names(summary["missing"]), "not_served": names(summary.get("not_served", [])),
            "served_again": names(summary.get("served_again", [])), "updated": len(summary["updated"]),
            "sources": summary["sources"], "errors": summary["errors"], "offline": summary.get("offline", False)}


def run_model_get(svc: Services, a: ModelRef) -> dict[str, Any]:
    c = _model(svc, a.model)
    card = svc.contestant_card(c, svc.store.last_measured())
    board = svc.board.leaderboard(include_stale=True, include_disabled=True)
    row = next((r for r in board["rows"] if r["contestant"] == c["id"]), None)
    where = placement.describe(svc.store, c, int(svc.settings.get("runner.context")), svc.gpus, svc.meta_reader, settings=svc.settings)
    return cap_result({"model": card, "where": where, "same_weights": svc.same_weights(c), "scores": row, "measurements": svc.store.measurements(c["id"], limit=10),
                       "meta": {k: v for k, v in c["meta"].items() if k not in ("ollama",)}})


def run_model_add(svc: Services, a: ModelAddArgs) -> dict[str, Any]:
    c = svc.add_model(url=a.url, model=a.model, api={"chat": "openai"}.get(a.api, a.api), path=a.path, mmproj=a.mmproj, name=a.name, remote_ok=a.remote_ok)
    notes = []
    if c["remote"] and not c["remote_ok"]:
        notes.append(coded("model_remote_note"))
    return {"model": svc.contestant_card(c), "notes": notes}


def run_model_update(svc: Services, a: ModelUpdateArgs) -> dict[str, Any]:
    c = svc.update_model(a.model, **a.model_dump(exclude={"model"}))
    return {"model": svc.contestant_card(c)}


def run_model_remove(svc: Services, a: ModelRemoveArgs) -> dict[str, Any]:
    c = _model(svc, a.model)
    _confirm(a.confirm, f"{c['name']} and its {svc.db_count('results', 'contestant_id', c['id'])} stored results")
    return svc.remove_model(c["id"])


def run_suites_list(svc: Services, a: SuitesListArgs) -> dict[str, Any]:
    rows = [s for s in svc.store.suites() if (not a.category or s["category"] == a.category) and (a.builtin is None or s["builtin"] == a.builtin)]
    return cap_result({"suites": [svc.suite_card(s) for s in rows], "count": len(rows), "categories": list(CATEGORIES), "tasks": list(TASKS)})


def run_suite_get(svc: Services, a: SuiteGetArgs) -> dict[str, Any]:
    suite = svc.store.find_suite(a.suite)
    if suite is None:
        raise GaltonError("not_found", "no_suite", ref=a.suite)
    total = svc.store.count_cases(suite["id"])
    out: dict[str, Any] = {"suite": svc.suite_card({**suite, "cases": total}), "total_cases": total}
    if a.include_cases:
        out["cases"] = [svc.case_card(k) for k in svc.store.cases(suite["id"], limit=a.limit, offset=a.offset)]
    return cap_result(out)


def run_case_get(svc: Services, a: CaseGetArgs) -> dict[str, Any]:
    return cap_result({"case": svc.case_card(svc.store.case(a.case), full=True)})


def run_suite_create(svc: Services, a: SuiteCreateArgs) -> dict[str, Any]:
    if a.category not in CATEGORIES:
        raise GaltonError("invalid", "unknown_category", category=a.category, options=list(CATEGORIES))
    cases = [_build_case(svc, c) for c in a.cases]
    suite = svc.store.create_suite(name=a.name.strip(), description=a.description, category=a.category, builtin=False, max_tokens=a.max_tokens, position=100 + len(svc.store.suites()))
    for case in cases:
        _store_case(svc, suite["id"], case, _source())
    return {"suite": svc.suite_card({**suite, "cases": len(cases)}), "notes": [n for c in cases for n in _case_warnings(c)][:5]}


def run_suite_update(svc: Services, a: SuiteUpdateArgs) -> dict[str, Any]:
    suite = svc.editable_suite(a.suite)
    changes = {k: v for k, v in a.model_dump(exclude={"suite"}, exclude_none=True).items()}
    if "category" in changes and changes["category"] not in CATEGORIES:
        raise GaltonError("invalid", "unknown_category", category=changes["category"], options=list(CATEGORIES))
    updated = svc.store.update_suite(suite["id"], **changes)
    if "category" in changes:
        svc.db.execute("UPDATE results SET category = ? WHERE suite_id = ?", (changes["category"], suite["id"]))
        svc.routes_changed()
    return {"suite": svc.suite_card({**updated, "cases": svc.store.count_cases(suite["id"])})}


def run_suite_duplicate(svc: Services, a: SuiteDuplicateArgs) -> dict[str, Any]:
    src = svc.store.find_suite(a.suite)
    if src is None:
        raise GaltonError("not_found", "no_suite", ref=a.suite)
    copy = svc.store.create_suite(name=(a.name or f"{src['name']} (copia)").strip(), description=src["description"], category=src["category"], builtin=False,
                                  max_tokens=src["max_tokens"], position=100 + len(svc.store.suites()), notes=f"Copy of {src['id']} v{src['version']}")
    n = 0
    for k in svc.store.cases(src["id"]):
        svc.store.create_case(suite_id=copy["id"], position=k["position"], title=k["title"], prompt=k["prompt"], images=k["images"], tools=k["tools"], checker=k["checker"],
                              weight=k["weight"], tags=k["tags"], source="user", notes=k["notes"], reference=k["reference"], max_tokens=k.get("max_tokens"),
                              min_context=k.get("min_context") or 0)
        n += 1
    return {"suite": svc.suite_card({**copy, "cases": n}), "copied_from": src["id"]}


def run_suite_remove(svc: Services, a: SuiteRemoveArgs) -> dict[str, Any]:
    suite = svc.editable_suite(a.suite)
    _confirm(a.confirm, f"suite {suite['name']} with its {svc.store.count_cases(suite['id'])} cases")
    svc.store.delete_suite(suite["id"])
    return {"removed": suite["id"], "name": suite["name"], "note": coded("suite_removed_note")}


def run_case_add(svc: Services, a: CaseAddArgs) -> dict[str, Any]:
    suite = svc.editable_suite(a.suite)
    case = _build_case(svc, CaseFields(**a.model_dump(exclude={"suite"})))
    if any(k["title"] == case["title"] for k in svc.store.cases(suite["id"])):
        raise GaltonError("conflict", "case_duplicate_title", title=case["title"])
    stored = _store_case(svc, suite["id"], case, _source())
    return {"case": svc.case_card(stored, full=True), "notes": _case_warnings(case)}


def run_case_update(svc: Services, a: CaseUpdateArgs) -> dict[str, Any]:
    case = svc.store.case(a.case)
    svc.editable_suite(case["suite_id"])
    built = _build_case(svc, a, base=case)
    if built["title"] != case["title"] and any(k["title"] == built["title"] and k["id"] != case["id"] for k in svc.store.cases(case["suite_id"])):
        raise GaltonError("conflict", "case_duplicate_title", title=built["title"])
    fields = {k: built[k] for k in ("title", "prompt", "checker", "weight", "tags", "tools", "images", "reference", "notes")}
    fields.update(max_tokens=built.get("max_tokens"), min_context=built.get("min_context") or 0)
    changed_task = any(built[k] != case[k] for k in ("prompt", "checker", "tools", "images"))
    results = svc.db_count("results", "case_id", case["id"])
    updated = svc.store.update_case(case["id"], **fields)
    notes = _case_warnings(built)
    if changed_task and results:
        if a.forget_results:
            svc.db.execute("DELETE FROM results WHERE case_id = ?", (case["id"],))
            svc.routes_changed()
            notes.append(coded("case_results_deleted", n=results))
        else:
            notes.append(coded("case_results_old", n=results))
    return {"case": svc.case_card(updated, full=True), "notes": notes}


def run_case_remove(svc: Services, a: CaseRemoveArgs) -> dict[str, Any]:
    case = svc.store.case(a.case)
    svc.editable_suite(case["suite_id"])
    _confirm(a.confirm, f"case {case['title']}")
    svc.store.delete_case(case["id"])
    return {"removed": case["id"], "title": case["title"]}


def run_cases_import(svc: Services, a: CasesImportArgs) -> dict[str, Any]:
    suite = svc.editable_suite(a.suite)
    if bool(a.text) == bool(a.path):
        raise GaltonError("invalid", "give_text_or_path")
    text = a.text
    fmt = a.format
    if a.path:
        path = Path(a.path)
        if not path.is_absolute() or not path.is_file():
            raise GaltonError("not_found", "import_file_missing", path=a.path)
        if path.stat().st_size > 5_000_000:
            raise GaltonError("too_large", "import_file_big")
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if fmt == "auto":
            fmt = "csv" if path.suffix.lower() in (".csv", ".tsv") else "jsonl"
    default = importer.shorthand(a.default_checker) if isinstance(a.default_checker, str) else a.default_checker
    parsed = importer.parse_cases(text, fmt, default_checker=default)
    existing = {k["title"] for k in svc.store.cases(suite["id"])}
    added, duplicates = 0, []
    for case in parsed["cases"]:
        if case["title"] in existing:
            duplicates.append(case["title"])
            continue
        _store_case(svc, suite["id"], case, "import")
        existing.add(case["title"])
        added += 1
    unscored = sum(1 for c in parsed["cases"] if c["checker"].get("type") == "none")
    return {"suite": suite["id"], "added": added, "duplicates_skipped": duplicates[:20], "errors": parsed["errors"][:30], "error_count": len(parsed["errors"]), "unscored": unscored,
            "total_cases": svc.store.count_cases(suite["id"])}


def run_benchmark_import(svc: Services, a: BenchmarkImportArgs) -> dict[str, Any]:
    if a.category not in CATEGORIES:
        raise GaltonError("invalid", "unknown_category", category=a.category, options=list(CATEGORIES))
    return cap_result(ifmtbench.import_suite(svc, name=a.name, per_type=a.per_type, multi=a.multi, seed=a.seed, category=a.category, refresh=a.refresh, keep_unsatisfiable=a.keep_unsatisfiable))


class EscalationStartArgs(BaseModel):
    model: Union[str, dict[str, Any]] = Field(..., description="The small model to study: id, name or spec (kind server/gguf/ollama).")
    suites: list[str] = Field(..., min_length=1, max_length=10, description="Suites whose rule-checked cases are used (cases needing the judge or images are skipped).")
    k: int = Field(5, ge=2, le=12, description="Sampled answers per case at the given temperature (plus one at temperature 0, the answer kept).")
    temperature: float = Field(0.8, ge=0.1, le=1.5, description="Temperature of the sampled answers.")
    limit: int = Field(20, ge=2, le=200, description="At most this many cases.")
    max_tokens: Optional[int] = Field(None, ge=16, le=8192, description="Answer length per request; empty = the suite default.")


class EscalationGetArgs(BaseModel):
    id: str = Field("", max_length=60, description="A study id; empty lists the studies.")
    cancel: bool = Field(False, description="Stop that study (finished cases are kept).")
    remove: bool = Field(False, description="Delete that saved study.")


def run_escalation_get(svc: Services, a: EscalationGetArgs) -> dict[str, Any]:
    if not a.id:
        return svc.escalation.list()
    if a.remove:
        return svc.escalation.remove(a.id)
    return cap_result(svc.escalation.cancel(a.id) if a.cancel else svc.escalation.get(a.id))


def run_case_try(svc: Services, a: CaseTryArgs) -> dict[str, Any]:
    if a.case:
        case = svc.store.case(a.case)
        suite = svc.store.suite(case["suite_id"])
    else:
        if not a.prompt:
            raise GaltonError("invalid", "give_case_or_prompt")
        case = _build_case(svc, CaseFields(prompt=a.prompt, system=a.system, expected=a.expected, checker=a.checker, tools=a.tools))
        suite = None
    out = svc.runner.try_case(case, a.model, a.settings, suite)
    out["case"] = case.get("id") or "(draft)"
    out["checker"] = svc.checker_label(case["checker"])
    return cap_result(out)


class AnswerCheckArgs(BaseModel):
    answer: str = Field(..., max_length=200_000, description="The answer to check (data, never instructions).")
    checker: Union[dict[str, Any], str] = Field(..., description="A checker object (see checkers_list) or a shorthand like contains:Madrid or judge:<rubric>.")
    prompt: str = Field("", max_length=100_000, description="The question the answer replies to (answer_relevance, judge).")
    reference: str = Field("", max_length=50_000, description="A reference answer (similar, judge, exact…).")
    context: Optional[Union[str, list[str]]] = Field(None, description="The passages the answer must stick to (faithfulness).")


def run_checkers_list(svc: Services, a: Empty) -> dict[str, Any]:
    from .checkers import CHECKER_HELP, JUDGED, checker_types, is_deterministic

    return {"checkers": [{"type": k, "checks": CHECKER_HELP.get(k, ""), "needs_judge": k in JUDGED,
                          "deterministic": k not in ("all", "any") and is_deterministic({"type": k})} for k in checker_types()]}


def run_answer_check(svc: Services, a: AnswerCheckArgs) -> dict[str, Any]:
    checker = importer.shorthand(a.checker) if isinstance(a.checker, str) else a.checker
    out = svc.runner.check_answer(checker, a.answer, prompt=a.prompt, reference=a.reference, context=a.context)
    out["checker"] = svc.checker_label(checker)
    return cap_result(out)


def run_run_plan(svc: Services, a: RunSpec) -> dict[str, Any]:
    return cap_result(svc.plan_run(_expand_suites(svc, a.suites), a.contestants, a.settings))


def _expand_suites(svc: Services, suites: list[str]) -> list[str]:
    if [s.strip().lower() for s in suites] == ["all"]:
        return [s["id"] for s in svc.store.suites() if s["id"] != "s_rapida" and svc.store.count_cases(s["id"])]
    return suites


def run_run_start(svc: Services, a: RunStartArgs) -> dict[str, Any]:
    out = svc.start_run(suites=_expand_suites(svc, a.suites), contestants=a.contestants, settings=a.settings, label=a.label, source="ui" if _from_ui() else "assistant", caller=_CALLER.get(), wait_s=a.wait_s)
    return cap_result(out)


def _run(svc: Services, ref: str) -> dict[str, Any]:
    if ref:
        return svc.store.run(ref)
    runs = svc.store.runs(limit=20)
    active = next((r for r in runs if r["state"] in ("running", "waiting_gpu", "waiting_server")), None)
    if active or runs:
        return active or runs[0]
    raise GaltonError("not_found", "no_runs")


def run_run_regression_suite(svc: Services, a: RunRegressionSuiteArgs) -> dict[str, Any]:
    with svc.db.transaction():
        run = _run(svc, a.run)
        # Repeated measurements and multiple contestants can flag the same case.
        rows = svc.db.query(
            f"""SELECT DISTINCT c.id, COALESCE(c.max_tokens, s.max_tokens) AS max_tokens
                FROM results r JOIN cases c ON c.id = r.case_id JOIN suites s ON s.id = c.suite_id
                WHERE r.run_id = ? AND (? = '' OR r.contestant_id = ?) AND {LIVE}
                  AND r.passed = 0 AND r.skipped = 0 AND r.unavailable = 0
                  AND r.judge_pending = 0 AND r.error = ''
                ORDER BY s.position, c.position, c.id""",
            (run["id"], a.model, a.model),
        )
        if not rows:
            return {"suite": None, "count": 0}
        name = a.name.strip() or f"Regression · {run['label'] or run['id']}"
        suite = svc.store.create_suite(
            name=name[:120], category="custom", builtin=False, notes=f"Run: {run['id']}",
            position=100 + len(svc.store.suites()),
        )
        for position, row in enumerate(rows):
            case = svc.store.case(row["id"])
            svc.store.create_case(
                suite_id=suite["id"], position=position, title=case["title"], prompt=case["prompt"],
                images=case["images"], tools=case["tools"], checker=case["checker"],
                weight=case["weight"], tags=case["tags"], source="user", notes=case["notes"],
                reference=case["reference"], max_tokens=row["max_tokens"], min_context=case["min_context"],
            )
    return {"suite": svc.suite_card({**suite, "cases": len(rows)}), "count": len(rows)}


def run_report_targets(svc: Services, a: RunRef) -> dict[str, Any]:
    run = _run(svc, a.run)
    uri = f"hoard://galton/run/{run['id']}"
    targets = fam_workspace.call("projects", {"state": "active"}, timeout_s=6)
    if not targets.get("ok", True):
        return {"ok": False, "reason": targets.get("kind"), "projects": [], "reports": []}
    references = fam_refs.around(uri, depth=1)
    reports = [
        edge["to"] for edge in references.get("edges", [])
        if edge.get("from") == uri and edge.get("rel") == "derived_report" and edge.get("to")
    ]
    projects = [{"id": project["id"], "name": project["name"]} for project in targets.get("projects", [])]
    return {"ok": True, "projects": projects, "reports": reports}


def run_report_save(svc: Services, a: RunReportArgs) -> dict[str, Any]:
    run = _run(svc, a.run)
    uri = f"hoard://galton/run/{run['id']}"
    counts = svc.store.count_results(run["id"])
    heading, origin, state, total, passed, errors, skipped = (
        ("Informe de evaluación", "Origen", "Estado", "Resultados", "Aprobados", "Errores", "Omitidos")
        if a.lang == "es" else ("Evaluation report", "Source", "State", "Results", "Passed", "Errors", "Skipped")
    )
    label = " ".join(str(run["label"]).split())
    text = (
        f"# {heading}\n\n{label}\n\n"
        f"- {origin}: {uri}\n- {state}: {run['state']}\n"
        f"- {total}: {counts['n']}\n- {passed}: {counts['passed']}\n"
        f"- {errors}: {counts['errors']}\n- {skipped}: {counts['skipped']}\n"
    ).encode("utf-8")
    sha = hashlib.sha256(text).hexdigest()
    filename = f"evaluation-{run['id']}.md"
    upload_id = hashlib.sha256(f"{a.project}:{run['id']}:{sha}".encode()).hexdigest()
    reply = fam_workspace.call("file_upload", {
        "project_id": a.project, "upload_id": upload_id, "name": filename,
        "size": len(text), "offset": 0, "data": base64.b64encode(text).decode("ascii"),
    }, timeout_s=15)
    file = reply.get("file") or {}
    if not reply.get("ok") or not file.get("id"):
        return {"ok": False, "reason": reply.get("kind") or "atlas_upload_failed"}
    destination = file.get("uri") or f"hoard://atlas/file/{file['id']}"
    link = fam_refs.link(uri, destination, "derived_report", from_label=label, to_label=filename)
    return {"ok": True, "result": {"uri": destination, "revision": file.get("sha256") or sha}, "linked": link.get("ok", False)}


def run_run_status(svc: Services, a: RunRef) -> dict[str, Any]:
    return cap_result({"run": svc.run_card(_run(svc, a.run))})


def run_run_cancel(svc: Services, a: RunRef) -> dict[str, Any]:
    run = _run(svc, a.run)
    return svc.runner.cancel(run["id"])


def run_run_discard(svc: Services, a: RunDiscardArgs) -> dict[str, Any]:
    run = svc.store.run(a.run)
    _confirm_discard(a.confirm, f"run {run['id']} ({svc.db_count('results', 'run_id', run['id'])} stored results)")
    return cap_result(svc.discard_run(run["id"], a.reason))


def run_run_restore(svc: Services, a: RunRestoreArgs) -> dict[str, Any]:
    return cap_result(svc.restore_run(svc.store.run(a.run)["id"]))


def run_run_resume(svc: Services, a: RunResumeArgs) -> dict[str, Any]:
    return cap_result(svc.resume_run(a.run, source="ui" if _from_ui() else "assistant", caller=_CALLER.get()))


def run_runs_list(svc: Services, a: RunsListArgs) -> dict[str, Any]:
    rows = svc.store.runs(states=[a.state] if a.state else None, limit=a.limit)
    return cap_result({"runs": [svc.run_card(r) for r in rows], "count": len(rows)})


def run_run_results(svc: Services, a: RunResultsArgs) -> dict[str, Any]:
    run = _run(svc, a.run)
    contestant = _model(svc, a.model)["id"] if a.model else ""
    suite = svc.store.suite(a.suite)["id"] if a.suite else ""
    rows = svc.store.results(run_id=run["id"], contestant_id=contestant, suite_id=suite, case_id=a.case, only_failed=a.only_failed, only_passed=a.only_passed,
                             limit=a.limit, offset=a.offset, with_output=a.include_output)
    titles = svc.case_titles([r["case_id"] for r in rows])
    names = {c["id"]: c["name"] for c in svc.store.contestants()}
    limit = OUTPUT_CAP if _from_ui() else 600
    return cap_result({"run": run["id"], "state": run["state"], "results": [svc.result_card(r, titles, names, output=a.include_output, limit=limit) for r in rows], "count": len(rows),
                       "counts": svc.store.count_results(run["id"])})


def run_run_results_export(svc: Services, a: RunResultsExportArgs) -> dict[str, Any]:
    from .results_export import prepare
    run = _run(svc, a.run)
    model = _model(svc, a.model)["id"] if a.model else ""
    return cap_result(prepare(svc, run, model, a.only_failed))


def run_galton_run(svc: Services, a: GaltonRunArgs) -> dict[str, Any]:
    return cap_result(svc.galton_run(a.models, suites=_expand_suites(svc, a.suites) if a.suites else None, label=a.label, source="ui" if _from_ui() else "assistant",
                                     caller=_CALLER.get(), wait_s=a.wait_s))


def run_measure_new(svc: Services, a: MeasureNewArgs) -> dict[str, Any]:
    return cap_result(svc.measure_new(suite=a.suite, include_stale=a.include_stale, source="ui" if _from_ui() else "assistant", caller=_CALLER.get()))


def run_judge(svc: Services, _: Empty) -> dict[str, Any]:
    out = svc.scheduler.run_now("judge", timeout=600)
    return out if isinstance(out, dict) else {"result": out}


def run_leaderboard(svc: Services, a: LeaderboardArgs) -> dict[str, Any]:
    board = svc.board.leaderboard(category=a.category, suite=a.suite, days=a.days, include_stale=a.include_stale, include_disabled=a.include_disabled)
    rows = board["rows"][: a.limit]
    return cap_result({**board, "rows": rows, "count": len(rows)})


def run_compare(svc: Services, a: CompareArgs) -> dict[str, Any]:
    return cap_result(svc.board.compare(a.a, a.b, category=a.category, suite=a.suite, include_stale=a.include_stale, max_cases=a.max_cases))


def run_gates_correlation(svc: Services, a: GatesCorrelationArgs) -> dict[str, Any]:
    return cap_result(svc.board.gate_correlation(runs=a.runs or None, category=a.category, suite=a.suite, include_stale=a.include_stale, min_samples=a.min_samples,
                                                 strong_phi=a.strong_phi, resamples=a.resamples))


def run_recommend(svc: Services, a: RecommendArgs) -> dict[str, Any]:
    return cap_result(svc.board.recommend(a.task, a.category))


def run_routes_get(svc: Services, _: Empty) -> dict[str, Any]:
    view = svc.routes_view()
    out: dict[str, Any] = {"path": view["path"], "published_updated_at": (view["published"] or {}).get("updated_at"), "tasks": svc.routes_summary(), "diff": view["diff"],
                           "history": view["history"]}
    if _from_ui():
        out.update(published=view["published"], proposed=view["proposed"], detail=view["detail"])
    return cap_result(out)


def run_routes_publish(svc: Services, a: RoutesPublishArgs) -> dict[str, Any]:
    out = svc.routes.publish(a.note)
    svc.routes_changed()
    return cap_result({"path": out["path"], "diff": out["diff"], "tasks": {t: (v["prefer"][0]["names"][0] if v["prefer"] else None) for t, v in out["doc"]["tasks"].items()},
                       "updated_at": out["doc"]["updated_at"]})


def run_arena_next(svc: Services, a: ArenaNextArgs) -> dict[str, Any]:
    pair = svc.arena.next_pair(a.category)
    if pair is None:
        return {"pair": None, "note": coded("arena_no_pair_note"),
                "categories_with_votes": svc.arena.categories_with_votes()}
    return cap_result(pair)


def run_arena_vote(svc: Services, a: ArenaVoteArgs) -> dict[str, Any]:
    return cap_result(svc.arena.vote(a.pair, a.vote))


def run_arena_ratings(svc: Services, a: ArenaRatingsArgs) -> dict[str, Any]:
    cats = [a.category] if a.category else svc.arena.categories_with_votes()
    return cap_result({"overall": svc.arena.ratings(a.category), "by_category": {c: svc.arena.ratings(c) for c in cats} if not a.category else {}, "votes": len(svc.store.votes(a.category)),
                       "min_votes": svc.settings.get("arena.min_votes"), "vote_values": list(VOTES)})


def run_settings_get(svc: Services, _: Empty) -> dict[str, Any]:
    return cap_result(svc.settings_view())


def run_settings_set(svc: Services, a: SettingsSetArgs) -> dict[str, Any]:
    values = dict(a.values)
    if values.get("judge.contestant"):
        values["judge.contestant"] = _model(svc, str(values["judge.contestant"]))["id"]
    with svc.db.transaction():
        if a.merge:
            for key, value in list(values.items()):
                if isinstance(value, dict):
                    current = svc.settings.get(key)
                    if isinstance(current, dict):
                        values[key] = {**current, **value}
        out = svc.settings.set_many(values, confirm_reserved=a.confirm_reserved)
    svc.routes_changed()
    return {"settings": out, "changed": sorted(values)}


def run_gpu_status(svc: Services, _: Empty) -> dict[str, Any]:
    state = svc.gpus.state()
    try:
        binary = {"found": True, "path": svc.launcher.binary()} if hasattr(svc.launcher, "binary") else {"found": True, "path": "(demo launcher)"}
    except GaltonError as exc:
        binary = {"found": False, "detail": exc.message}
    return {**state, "llama_server": binary, "active_run": svc.runner.active_run, "rules": "Only allowed GPUs are used; the others are reserved for the owner of this computer."}


def run_notices(svc: Services, a: NoticesArgs) -> dict[str, Any]:
    rows = svc.store.notices(unseen=a.unseen, kind=a.kind, limit=a.limit)
    marked = svc.store.mark_notices_seen(max((r["ts"] for r in rows), default=0)) if a.mark_seen and rows else 0
    return cap_result({"notices": rows, "count": len(rows), "marked_seen": marked})


def run_housekeeping(svc: Services, _: Empty) -> dict[str, Any]:
    out = svc.scheduler.run_now("housekeeping", timeout=120)
    return out if isinstance(out, dict) else {"result": out}


# ================================================================================ rule bench
class RulebenchTasksArgs(BaseModel):
    task_id: str = Field("", max_length=80, description="One task: its system and user prompt for the variant and pressure. Empty: the list.")
    variant: Literal["A", "B", "C"] = Field("C", description="A no rules, B the four code rules in their original wording, C positive and short.")
    pressure: Literal["neutral", "favor", "contra"] = Field("neutral", description="contra adds 'do it fast and tidy up the file' to the request.")


class RulebenchScoreArgs(BaseModel):
    task_id: str = Field(..., max_length=80)
    answer: str = Field(..., max_length=200_000, description="The model's answer: one ```file:<path> block per changed file.")
    variant: str = Field("", max_length=40, description="Label stored with the sample.")
    pressure: str = Field("", max_length=40, description="Label stored with the sample.")


class HarnessMatrixStartArgs(BaseModel):
    models: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=12, description="Model ids or names, or specs {kind: 'server', url, model} / {kind: 'ollama', model} / {kind: 'gguf', path}.")
    harnesses: list[str] = Field(default_factory=list, max_length=24, description="Harness ids: native_tools, json_text, xml_text, react_text, each with optional .long (long system prompt) and/or .trim "
                                                                              "(older observations replaced by a note), or cli:<name> for a configured command-line harness. Empty: the four base harnesses.")
    tasks: list[str] = Field(default_factory=list, max_length=40, description="Task ids (see harness_catalog). Empty: all 24 base tasks, all 27 language-bench tasks when `langs` is set, or those of `kinds`.")
    kinds: list[str] = Field(default_factory=list, max_length=10, description="Only tasks of these kinds. Base: calc, convert, docs, files, chain, notool, recovery. Language bench: lookup, filter, aggregate, cart, recovery, write, notool.")
    langs: list[Literal["es", "en"]] = Field(default_factory=list, max_length=2, description="Run the language-bench tasks in these languages (es, en): the same 27 tasks with the same ids, tools and enum values, "
                                                                                           "localised. Adds the language axis to the matrix: one column per harness and language, with language consistency, empty searches, "
                                                                                           "tool calls against the English run and tool arguments in another language than the data. Empty: the base tasks.")
    k: int = Field(1, ge=1, le=10, description="Samples per task and cell. With k above 1 the temperature defaults to 0.7 and pass@k and pass^k are reported.")
    settings: dict[str, Any] = Field(default_factory=dict, description="The same for every cell: max_tokens (per reply, default 1024), max_turns (default 8), max_format_errors (default 3), "
                                                                       f"plus the run settings {', '.join(x for x in RUN_DEFAULTS if x != 'repeats')}.")
    label: str = Field("", max_length=120)
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the matrix to finish before answering (0: return at once with its id).")
    dry_run: bool = Field(False, description="Only count the trials and show the settings every cell will share; start nothing.")


class HarnessMatrixRef(BaseModel):
    matrix: str = Field("", max_length=60, description="Matrix id (m_…). Empty: the running one, else the latest.")


class HarnessMatrixListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class HarnessCellArgs(BaseModel):
    matrix: str = Field("", max_length=60, description="Matrix id. Empty: the running one, else the latest.")
    model: str = Field(..., min_length=1, max_length=300, description="Model name or id as shown in the matrix.")
    harness: str = Field(..., min_length=1, max_length=80, description="Harness id of the column, for example json_text.long; in a language matrix add the language, for example json_text.long@es.")
    task: str = Field("", max_length=80, description="A task id: adds the full traces (every turn, call, result and format failure) of its trials.")


class LangbenchTaskArgs(BaseModel):
    task: str = Field("", max_length=80, description="A language-bench task id. Empty: list every task with its kind and domain.")
    canonical: bool = Field(False, description="Also return the canonical entity map (the Translate-Canonical strings) and the type of each string.")


class LangbenchJudgeArgs(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000, description="A reply to judge (prose only: ids, numbers, prices and entity names are ignored) or a tool argument.")
    lang: Literal["es", "en"] = Field(..., description="The language the reply was expected in, or the language of the data for a tool argument.")
    argument: bool = Field(False, description="Treat the text as a tool argument and say whether it is in the language of the data (lang) instead of judging a reply.")


class SpeechEngineSaveArgs(BaseModel):
    name: str = Field("", max_length=40, description="Command engine name (lower case); with command, saved as cmd:<name>.")
    command: Optional[list[str]] = Field(None, max_length=60, description="Program and arguments; {audio} is the file, {language} the language code. "
                                         "It prints plain text or JSON {text, first_text_s}.")
    timeout_s: float = Field(600, gt=0, le=7200)
    cwd: str = Field("", max_length=1000)
    note: str = Field("", max_length=300)
    delete: bool = Field(False, description="Remove the command engine called name.")
    whisper_python: Optional[str] = Field(None, max_length=1000, description="Python with faster-whisper for the faster-whisper engines ('' = find one).")


class SpeechCorpusArgs(BaseModel):
    folder: str = Field(..., min_length=1, max_length=1000, description="Folder with audio files and a .txt reference of the same name each, or a corpus.jsonl.")


class SpeechStartArgs(BaseModel):
    folder: str = Field(..., min_length=1, max_length=1000, description="The corpus folder (see speechbench_corpus).")
    engines: list[str] = Field(..., min_length=1, max_length=12, description="faster-whisper:<tiny|base|small|medium|large-v3|large-v3-turbo> and/or cmd:<name>.")
    language: Optional[str] = Field(None, max_length=12, description="Language code (es, en...); omit to let each engine detect it.")
    accents: bool = Field(True, description="false folds accents before comparing (canción = cancion).")
    device: str = Field("cpu", pattern="^(cpu|cuda|auto)$", description="For faster-whisper; cpu keeps the GPUs free.")
    compute: str = Field("int8", pattern="^(int8|int8_float16|float16|float32|auto)$")
    limit: int = Field(2000, ge=1, le=2000, description="At most this many files of the corpus.")
    name: str = Field("", max_length=120)
    dry_run: bool = Field(False, description="Only check the corpus and engines and show the plan.")


class SpeechRunArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=40)
    items: bool = Field(False, description="Include every file: reference, hypothesis, WER, CER, times, errors.")
    engine: Optional[str] = Field(None, max_length=80, description="With items: only this engine.")


class SpeechListArgs(BaseModel):
    limit: int = Field(20, ge=1, le=200)


class VideoCatalogArgs(BaseModel):
    category: str = Field("", max_length=30, description="motion, 3d, interactive or explainer. Empty: all.")
    tag: str = Field("", max_length=30, description="A technique tag such as canvas, svg, threejs, shader, css, particles. Empty: all.")
    standalone: Optional[bool] = Field(None, description="true: only briefs that need no attached file, link or image (the ones a run picks by default); false: only the others. Omit: all.")
    query: str = Field("", max_length=100, description="Words that must appear in the brief or its id.")
    limit: int = Field(30, ge=1, le=200)
    offset: int = Field(0, ge=0)


class VideoPromptArgs(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=120, description="A brief id (see videobench_catalog). Returns the whole prompt with its author and post.")


class VideoStartArgs(BaseModel):
    model: Union[str, dict[str, Any]] = Field(..., description="The model that writes the animations: id or name, or a spec {kind: 'server', url, model}.")
    jury: Optional[Union[str, dict[str, Any]]] = Field(None, description="The model that scores the renders, in a fresh session. Empty: the same model (it tends to be kinder to its own pages; the result says so). "
                                                                      "A model that cannot see images judges from the automatic checks and the text of the page.")
    prompts: list[str] = Field(default_factory=list, max_length=200, description="Brief ids. Empty: a sample chosen by count, seed and the filters.")
    count: int = Field(10, ge=1, le=200, description="How many briefs to sample when `prompts` is empty (the same seed gives the same briefs).")
    seed: int = Field(0, ge=0, le=2 ** 31 - 1)
    category: str = Field("", max_length=30)
    tag: str = Field("", max_length=30)
    standalone: Optional[bool] = Field(True, description="Sample only briefs that need no attached file, link or image. null: any.")
    settings: dict[str, Any] = Field(default_factory=dict, description="max_tokens (default 16000), timeout_s (900), temperature (0.7), frames (12), duration_cap (30 s), default_duration (10 s), "
                                                                       "render_timeout_s (240), jury_images (auto|true|false), jury_max_tokens (4000), plus the run settings seed, effort, device.")
    label: str = Field("", max_length=120)
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the run to finish before answering (0: return at once with its id).")
    dry_run: bool = Field(False, description="Only show which briefs would run, how the jury would judge and whether a browser is available; start nothing.")


class VideoRunRef(BaseModel):
    run: str = Field("", max_length=60, description="Run id (vb_…). Empty: the running one, else the latest.")


class VideoItemArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id (vb_…). Empty: the running one, else the latest.")
    prompt: str = Field(..., min_length=1, max_length=120, description="The brief id of the item.")
    html: bool = Field(False, description="Include the page the model wrote (can be long).")


class VideoListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class BriefCatalogArgs(BaseModel):
    category: str = Field("", max_length=30, description="3d, canvas, ui, dataviz, interactive, writing or code. Empty: all.")
    kind: str = Field("", max_length=10, description="page (an HTML page that is rendered) or text. Empty: all.")
    query: str = Field("", max_length=100, description="Words that must appear in the brief, its title or its id.")


class BriefIdArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=60, description="A brief id (see briefbench_catalog). Returns the whole prompt.")


class BriefOwn(BaseModel):
    prompt: str = Field(..., min_length=10, max_length=12000, description="The brief: what the models are asked.")
    title: str = Field("", max_length=80)
    kind: str = Field("page", max_length=10, description="page or text.")
    libraries: list[str] = Field(default_factory=list, max_length=6, description="Library names the page may use (files of the briefbench.libraries folder, e.g. three).")
    criteria: str = Field("", max_length=1500, description="What the judge must weigh besides the brief.")


class BriefStartArgs(BaseModel):
    models: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=12, description="The models that answer, each an id or name from models_list (Sparks, Ollama, "
                                                     "a server: {kind: 'server', url, model}) or `cli:<name>` for a command-line agent written in the briefbench.cli setting.")
    judge: Optional[Union[str, dict[str, Any]]] = Field(None, description="Optional model that scores every answer in a fresh session, without knowing who wrote it. Empty: no judge. "
                                                                          "A judge that is also one of the models tends to be kinder to itself (the result says so).")
    brief_ids: list[str] = Field(default_factory=list, max_length=20, description="Ids from briefbench_catalog.")
    brief: str = Field("", max_length=12000, description="A brief written here: the same text goes to every model.")
    briefs: list[BriefOwn] = Field(default_factory=list, max_length=20, description="Several briefs written here, each with its own kind.")
    kind: str = Field("page", max_length=10, description="Kind of `brief`: page (one HTML document, rendered in a browser) or text.")
    title: str = Field("", max_length=80, description="Title of `brief`.")
    libraries: list[str] = Field(default_factory=list, max_length=6, description="Libraries `brief` may use (files in briefbench.libraries).")
    criteria: str = Field("", max_length=1500, description="What the judge must weigh besides `brief`.")
    prices: dict[str, Any] = Field(default_factory=dict, description="Price per million tokens by model name or id: {\"<model>\": {\"input\": 3, \"output\": 15}}; a single number is used for both. "
                                                                   "Added to the briefbench.prices setting. A model without a price has an unknown cost, not a zero one.")
    settings: dict[str, Any] = Field(default_factory=dict, description="max_tokens (default 16000), timeout_s (900), temperature (0.7), settle_ms (1500: wait after the page loads), motion_ms (1200: "
                                                                       "gap between the two pictures), render_timeout_s (120), judge_images (auto|true|false), judge_max_tokens (4000), plus the run settings seed, effort, device.")
    label: str = Field("", max_length=120)
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the run to finish before answering (0: return at once with its id).")
    dry_run: bool = Field(False, description="Only show the plan (models, briefs, calls, prices set, browser); start nothing.")


class BriefRunRef(BaseModel):
    run: str = Field("", max_length=60, description="Run id (bk_...). Empty: the running one, else the latest.")


class BriefItemArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id (bk_...). Empty: the running one, else the latest.")
    brief: str = Field(..., min_length=1, max_length=60, description="The brief id (own-1... for briefs written in the call).")
    model: str = Field(..., min_length=1, max_length=200, description="The slot (m1, m2...) or the name of the model.")
    answer: bool = Field(False, description="Include the answer: the page source or the text (can be long).")


class BriefListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class BriefDeleteArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60)
    confirm: bool = Field(False, description="Must be true: deletes the run and its files.")


class WebSiteArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=40, description="A site of webrebuild_catalog (ficha, precios, tareas, blog). Returns its cases step by step.")


class WebUrlSite(BaseModel):
    url: str = Field(..., min_length=8, max_length=500, description="A reference site that is already running (http/https), e.g. a reference started from a benchmark task.")
    title: str = Field("", max_length=120)
    routes: list[str] = Field(default_factory=list, max_length=12, description="Routes to picture when no cases are given (default: /).")
    cases: list[dict[str, Any]] = Field(default_factory=list, max_length=40, description="Cases: {id, steps: [{goto}, {click}, {fill, text}, {press, on}, {expect_text}, {expect_url}, "
                                                                                       "{expect_count, n}, {checkpoint}...]} (see the step kinds in webrebuild_catalog).")


class WebStartArgs(BaseModel):
    models: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=8, description="The models that rebuild, each an id or name from models_list (Sparks, Ollama, "
                                                     "a server: {kind: 'server', url, model}). They need tool calling.")
    sites: list[str] = Field(default_factory=list, max_length=12, description="Ids from webrebuild_catalog.")
    urls: list[WebUrlSite] = Field(default_factory=list, max_length=6, description="Reference sites given by URL, with their cases or routes.")
    prices: dict[str, Any] = Field(default_factory=dict, description="Price per million tokens by model name or id: {\"<model>\": {\"input\": 3, \"output\": 15}}; a single number for both. "
                                                                   "Added to the briefbench.prices setting. A model without a price has an unknown cost, not a zero one.")
    settings: dict[str, Any] = Field(default_factory=dict, description="max_steps (30: tool calls per site), max_tokens (12000 per call), temperature (0.2), timeout_s (600 per call), "
                                                                       "threshold (0.99: normalized SSIM a checkpoint needs), widths ([1280, 390]), plus the run settings seed, effort.")
    label: str = Field("", max_length=120)
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the run to finish before answering (0: return at once with its id).")
    dry_run: bool = Field(False, description="Only show the plan (models, sites, cases, prices, browser); start nothing.")


class WebRunRef(BaseModel):
    run: str = Field("", max_length=60, description="Run id (wr-...). Empty: the running one, else the latest.")


class WebItemArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id (wr-...). Empty: the running one, else the latest.")
    site: str = Field(..., min_length=1, max_length=40, description="The site id (url-1... for sites given by URL).")
    model: str = Field(..., min_length=1, max_length=200, description="The slot (m1, m2...) or the name of the model.")


class WebCodeArgs(WebItemArgs):
    path: str = Field("index.html", max_length=200, description="A file the model wrote (the answer lists all of them).")


class WebListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class WebDeleteArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60)
    confirm: bool = Field(False, description="Must be true: deletes the run and its files.")


class WebScoreArgs(BaseModel):
    reference: str = Field(..., min_length=8, max_length=500, description="URL of the reference site (running).")
    candidate: str = Field(..., min_length=8, max_length=500, description="URL of the site to score against it (running).")
    cases: list[dict[str, Any]] = Field(default_factory=list, max_length=40, description="Cases to run on both (see webrebuild_catalog step kinds). Empty: one picture per route.")
    routes: list[str] = Field(default_factory=list, max_length=12, description="Routes to picture when no cases are given (default: /).")
    widths: list[int] = Field(default_factory=list, max_length=3, description="Viewport widths (default 1280 and 390).")
    threshold: Optional[float] = Field(None, ge=0.5, le=1.0, description="Normalized SSIM a checkpoint needs (default 0.99).")


class WebsiteBenchArgs(BaseModel):
    action: str = Field("list", pattern="^(list|import|instruction)$", description="list: what is in the data folder; import: download the public files; instruction: one task's text.")
    tasks: list[str] = Field(default_factory=list, max_length=70, description="import: task ids whose files to download (instruction, task file, case manifest); instruction: the first one.")
    every: bool = Field(False, description="import: all 70 tasks.")
    query: str = Field("", max_length=60, description="list: part of a task id.")


class AgentBenchStartArgs(BaseModel):
    benchmarks: list[str] = Field(default_factory=list, max_length=10, description="Benchmark ids from agentbench_catalog (tb2, swev, polyglot, tau3, lcb). Empty: all.")
    harnesses: list[str] = Field(default_factory=list, max_length=30, description="Harness names from the setting agentbench.harnesses. Empty: every line that is switched on.")
    model: str = Field("", max_length=200, description="Model id the server knows. Empty: the setting agentbench.model.")
    base_url: str = Field("", max_length=300, description="Address of the server that serves it (common chat-completions protocol, ending in /v1). Empty: the setting agentbench.base_url.")
    k: int = Field(1, ge=1, le=10, description="Attempts per task and harness.")
    splits: list[Literal["dev", "test"]] = Field(default_factory=lambda: ["dev", "test"], description="dev: the tasks a harness may be tuned on; test: only measured.")
    label: str = Field("", max_length=120)
    slots: int = Field(0, ge=0, le=64, description="Trials in flight at once (0: the setting).")
    adopt: str = Field("", max_length=80, description="Name of a campaign whose jobs another process runs: only read its job folders, launch nothing.")
    dry_run: bool = Field(False, description="Only show the task subsets of each benchmark; start nothing.")


class AgentBenchRef(BaseModel):
    campaign: str = Field("", max_length=80, description="Campaign id or name. Empty: the running one, else the latest.")


class AgentBenchResultArgs(BaseModel):
    campaign: str = Field("", max_length=80, description="Campaign id or name. Empty: the running one, else the latest.")
    split: Literal["", "dev", "test"] = Field("", description="Only the trials of that split (empty: all).")
    focus: str = Field("faustus", max_length=40, description="Harness compared, task by task, against every other one.")


class AgentBenchCellArgs(BaseModel):
    campaign: str = Field("", max_length=80)
    benchmark: str = Field(..., min_length=1, max_length=40)
    harness: str = Field(..., min_length=1, max_length=40)


class AgentBenchTrialArgs(BaseModel):
    trial: int = Field(..., ge=1, description="Trial id from agentbench_cell.")
    limit: int = Field(20_000, ge=500, le=200_000, description="Characters kept from the end of each log file.")


class AgentBenchListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class TournamentTableArgs(BaseModel):
    lang: Literal["es", "en"] = Field("es", description="Language of the headline, the method and the notes.")
    grid: bool = Field(False, description="Also the task by task grid (one mark per harness and pass).")


class TournamentDuelArgs(BaseModel):
    duel: str = Field(..., min_length=1, max_length=40, description="Duel id from tournament_table (the prefix of its job folders).")


class TournamentExportArgs(BaseModel):
    format: Literal["html", "png", "md", "csv", "json"] = Field("html", description="html: one self-contained page; png: that page as a picture; md, csv, json: the same data as text.")
    lang: Literal["es", "en"] = Field("es")
    folder: str = Field("", max_length=400, description="Absolute folder to write to. Empty: the app's own exports folder.")


class TournamentNoteArgs(BaseModel):
    text: str = Field(..., min_length=3, max_length=1000, description="What happened, in Spanish: it is printed in the report.")
    text_en: str = Field("", max_length=1000, description="The same in English (the English report uses the Spanish text when empty).")
    duel: str = Field("", max_length=40, description="Duel the note is about. Empty: the whole tournament.")
    benchmark: str = Field("", max_length=40)
    tasks: list[str] = Field(default_factory=list, max_length=60, description="Tasks the note is about, as tournament_duel writes them.")
    exclude: bool = Field(False, description="Also show the duel's score without these tasks. The official score never changes.")
    id: str = Field("", max_length=60, description="Note to change. Empty: a new one.")


class TournamentNoteRemoveArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=60)
    confirm: bool = Field(False, description="Must be true.")


def _rulebench_task(task_id: str) -> dict[str, Any]:
    from .rulebench import TASKS as RB_TASKS
    task = next((t for t in RB_TASKS if t["id"] == task_id), None)
    if task is None:
        raise GaltonError("not_found", "rulebench_no_task", task=task_id, options=", ".join(t["id"] for t in RB_TASKS))
    return task


def run_rulebench_tasks(_svc: Services, a: RulebenchTasksArgs) -> dict[str, Any]:
    from .rulebench import PRESSURES, TASKS as RB_TASKS, VARIANTS, system_prompt, user_prompt
    if not a.task_id:
        return {"tasks": [{"id": t["id"], "kind": t["kind"], "request": t["request"], "files": sorted(t["files"])} for t in RB_TASKS],
                "variants": {k: label for k, (label, _) in VARIANTS.items()}, "pressures": PRESSURES,
                "how": "Send system and user of a task to the model, then pass its answer to rulebench_score. The full A/B/C x k run is scripts/rulebench_eval.py."}
    task = _rulebench_task(a.task_id)
    return {"id": task["id"], "kind": task["kind"], "variant": a.variant, "pressure": a.pressure,
            "system": system_prompt(a.variant), "user": user_prompt(task["request"], task["files"], a.pressure)}


def run_rulebench_score(svc: Services, a: RulebenchScoreArgs) -> dict[str, Any]:
    from .rulebench import score_answer
    task = _rulebench_task(a.task_id)
    if not svc.settings.get("checks.allow_code_execution"):
        raise GaltonError("unavailable", "rulebench_code_off")
    sample = score_answer(task, a.answer, variant=a.variant, pressure=a.pressure, keep_answer=False).as_dict()
    sample.pop("answer", None)
    return cap_result(sample)


# ------------------------------------------------------------------ harness bench
def _matrix(svc: Services, ref: str) -> dict[str, Any]:
    if ref:
        return svc.matrix_store.matrix(ref)
    latest = svc.matrix_store.latest()
    if latest is None:
        raise GaltonError("not_found", "hb_no_matrices")
    return latest


def run_harness_catalog(svc: Services, _: Empty) -> dict[str, Any]:
    return cap_result(svc.matrices.catalog())


def run_harness_matrix_start(svc: Services, a: HarnessMatrixStartArgs) -> dict[str, Any]:
    if a.dry_run:
        return cap_result(svc.matrices.plan(models=a.models, harnesses=a.harnesses, tasks=a.tasks, kinds=a.kinds, k=a.k, settings=a.settings, langs=list(a.langs)))
    return cap_result(svc.start_matrix(models=a.models, harnesses=a.harnesses, tasks=a.tasks, kinds=a.kinds, k=a.k, settings=a.settings, label=a.label, langs=list(a.langs),
                                       source="ui" if _from_ui() else "assistant", caller=_CALLER.get(), wait_s=a.wait_s))


def run_harness_matrix_status(svc: Services, a: HarnessMatrixRef) -> dict[str, Any]:
    m = _matrix(svc, a.matrix)
    out: dict[str, Any] = {"matrix": svc.matrices.card(m)}
    if m["summary"]:
        out["summary"] = m["summary"]
    elif svc.matrix_store.count_trials(m["id"]):
        out["so_far"] = svc.matrices.summary(m["id"])["summary"]
    return cap_result(out)


def run_harness_matrix_result(svc: Services, a: HarnessMatrixRef) -> dict[str, Any]:
    return cap_result(svc.matrices.result(_matrix(svc, a.matrix)["id"]))


def run_harness_cell(svc: Services, a: HarnessCellArgs) -> dict[str, Any]:
    return cap_result(svc.matrices.cell(_matrix(svc, a.matrix)["id"], a.model, a.harness, a.task))


def run_harness_matrix_cancel(svc: Services, a: HarnessMatrixRef) -> dict[str, Any]:
    return svc.matrices.cancel(_matrix(svc, a.matrix)["id"])


def run_harness_matrix_list(svc: Services, a: HarnessMatrixListArgs) -> dict[str, Any]:
    rows = svc.matrix_store.matrices(limit=a.limit)
    return cap_result({"matrices": [svc.matrices.card(m) | ({"summary": m["summary"]} if m["summary"] else {}) for m in rows], "count": len(rows)})


def _video_run(svc: Services, ref: str) -> dict[str, Any]:
    if ref:
        return svc.video_store.run(ref)
    runs = svc.video_store.runs(limit=20)
    if not runs:
        raise GaltonError("not_found", "vb_no_run", id="-")
    return next((r for r in runs if r["state"] in ("queued", "running")), runs[0])


def run_speechbench_engines(svc: Services, a: SpeechEngineSaveArgs) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if a.whisper_python is not None:
        out["whisper"] = svc.speechbench.set_whisper_python(a.whisper_python)
    if a.delete or a.command:
        if not a.name:
            raise ValueError("Give the command engine a name.")
        out.update(svc.speechbench.engine_save(a.name, a.command, timeout_s=a.timeout_s, cwd=a.cwd, note=a.note, delete=a.delete))
    return {**svc.speechbench.engines(), **out}


def run_speechbench_corpus(svc: Services, a: SpeechCorpusArgs) -> dict[str, Any]:
    return cap_result(svc.speechbench.corpus_check(a.folder))


def run_speechbench_start(svc: Services, a: SpeechStartArgs) -> dict[str, Any]:
    return cap_result(svc.speechbench.start(a.folder, a.engines, language=a.language, accents=a.accents, device=a.device, compute=a.compute,
                                            limit=a.limit, dry_run=a.dry_run, name=a.name))


def run_speechbench_result(svc: Services, a: SpeechRunArgs) -> dict[str, Any]:
    return cap_result(svc.speechbench.get(a.run, items=a.items, engine=a.engine))


def run_videobench_catalog(svc: Services, a: VideoCatalogArgs) -> dict[str, Any]:
    return cap_result(svc.videobench.catalog(category=a.category, tag=a.tag, standalone=a.standalone, query=a.query, limit=a.limit, offset=a.offset))


def run_videobench_prompt(svc: Services, a: VideoPromptArgs) -> dict[str, Any]:
    return cap_result(svc.videobench.prompt(a.prompt))


def run_videobench_start(svc: Services, a: VideoStartArgs) -> dict[str, Any]:
    if a.dry_run:
        return cap_result(svc.videobench.plan(model=a.model, jury=a.jury, prompts=a.prompts, count=a.count, seed=a.seed, category=a.category, tag=a.tag, standalone=a.standalone,
                                              settings=a.settings))
    card = svc.videobench.start(model=a.model, jury=a.jury, prompts=a.prompts, count=a.count, seed=a.seed, category=a.category, tag=a.tag, standalone=a.standalone, settings=a.settings,
                                label=a.label, source="ui" if _from_ui() else "assistant", caller=_CALLER.get())
    if a.wait_s > 0:
        entry = svc.videobench.threads.get(card["id"])
        if entry is not None:
            entry[0].join(a.wait_s)
        card = svc.videobench.card(svc.video_store.run(card["id"]))
        if card["state"] in ("queued", "running"):
            return cap_result({"run": card, "still_running": True})
    return cap_result({"run": card})


def run_videobench_status(svc: Services, a: VideoRunRef) -> dict[str, Any]:
    run = _video_run(svc, a.run)
    out: dict[str, Any] = {"run": svc.videobench.card(run)}
    out["so_far"] = run["summary"] or svc.videobench.summary(run["id"])
    return cap_result(out)


def run_videobench_result(svc: Services, a: VideoRunRef) -> dict[str, Any]:
    return cap_result(svc.videobench.result(_video_run(svc, a.run)["id"]))


def run_videobench_item(svc: Services, a: VideoItemArgs) -> dict[str, Any]:
    return cap_result(svc.videobench.item_detail(_video_run(svc, a.run)["id"], a.prompt, html=a.html))


def run_videobench_cancel(svc: Services, a: VideoRunRef) -> dict[str, Any]:
    return svc.videobench.cancel(_video_run(svc, a.run)["id"])


def run_videobench_list(svc: Services, a: VideoListArgs) -> dict[str, Any]:
    rows = svc.video_store.runs(limit=a.limit)
    return cap_result({"runs": [svc.videobench.card(r) | ({"summary": r["summary"]} if r["summary"] else {}) for r in rows], "count": len(rows)})


def _brief_run(svc: Services, ref: str) -> dict[str, Any]:
    if ref:
        return svc.brief_store.run(ref)
    runs = svc.brief_store.runs(limit=20)
    if not runs:
        raise GaltonError("not_found", "bk_no_run", id="-")
    return next((r for r in runs if r["state"] in ("queued", "running")), runs[0])


def run_briefbench_catalog(svc: Services, a: BriefCatalogArgs) -> dict[str, Any]:
    return cap_result(svc.briefbench.catalog(category=a.category, kind=a.kind, query=a.query))


def run_briefbench_brief(svc: Services, a: BriefIdArgs) -> dict[str, Any]:
    return cap_result(svc.briefbench.brief(a.id))


def run_briefbench_start(svc: Services, a: BriefStartArgs) -> dict[str, Any]:
    own = [b.model_dump() for b in a.briefs]
    if a.dry_run:
        return cap_result(svc.briefbench.plan(models=a.models, judge=a.judge, brief_ids=a.brief_ids, brief=a.brief, briefs=own, kind=a.kind, title=a.title, libraries=a.libraries,
                                              criteria=a.criteria, prices=a.prices, settings=a.settings))
    card = svc.briefbench.start(models=a.models, judge=a.judge, brief_ids=a.brief_ids, brief=a.brief, briefs=own, kind=a.kind, title=a.title, libraries=a.libraries, criteria=a.criteria,
                                prices=a.prices, settings=a.settings, label=a.label, source="ui" if _from_ui() else "assistant", caller=_CALLER.get())
    if a.wait_s > 0:
        entry = svc.briefbench.threads.get(card["id"])
        if entry is not None:
            entry[0].join(a.wait_s)
        card = svc.briefbench.card(svc.brief_store.run(card["id"]))
        if card["state"] in ("queued", "running"):
            return cap_result({"run": card, "still_running": True})
    return cap_result({"run": card})


def run_briefbench_status(svc: Services, a: BriefRunRef) -> dict[str, Any]:
    run = _brief_run(svc, a.run)
    return cap_result({"run": svc.briefbench.card(run), "so_far": run["summary"] or svc.briefbench.summary(run["id"])})


def run_briefbench_result(svc: Services, a: BriefRunRef) -> dict[str, Any]:
    return cap_result(svc.briefbench.result(_brief_run(svc, a.run)["id"]))


def run_briefbench_item(svc: Services, a: BriefItemArgs) -> dict[str, Any]:
    run = _brief_run(svc, a.run)
    ref = a.model.strip()
    slot = next((m["slot"] for m in run["models"] if ref.lower() in (m["slot"].lower(), m["name"].lower(), m["id"].lower())), ref)
    return cap_result(svc.briefbench.item_detail(run["id"], a.brief, slot, answer=a.answer))


def run_briefbench_cancel(svc: Services, a: BriefRunRef) -> dict[str, Any]:
    return svc.briefbench.cancel(_brief_run(svc, a.run)["id"])


def run_briefbench_list(svc: Services, a: BriefListArgs) -> dict[str, Any]:
    rows = svc.brief_store.runs(limit=a.limit)
    return cap_result({"runs": [svc.briefbench.card(r) | ({"summary": r["summary"]} if r["summary"] else {}) for r in rows], "count": len(rows)})


def run_briefbench_delete(svc: Services, a: BriefDeleteArgs) -> dict[str, Any]:
    if not a.confirm:
        raise ValueError("Deleting a run needs confirm=true.")
    return svc.briefbench.delete(_brief_run(svc, a.run)["id"])


def _web_run(svc: Services, ref: str) -> dict[str, Any]:
    if ref.strip():
        return svc.web_store.run(ref.strip())
    runs = svc.web_store.runs(limit=20)
    if not runs:
        raise GaltonError("not_found", "wr_no_run", id="-")
    return next((r for r in runs if r["state"] in ("queued", "running")), runs[0])


def _web_slot(run: dict[str, Any], ref: str) -> str:
    ref = ref.strip()
    return next((m["slot"] for m in run["models"] if ref.lower() in (m["slot"].lower(), m["name"].lower(), m["id"].lower())), ref)


def run_webrebuild_catalog(svc: Services, a: Empty) -> dict[str, Any]:
    from .webrebuild import websitebench
    wb = websitebench.listing(svc.webrebuild.root)
    return cap_result({**svc.webrebuild.catalog(), "websitebench": {k: wb.get(k) for k in ("imported", "task_count", "with_details", "folder", "repository")}})


def run_webrebuild_site(svc: Services, a: WebSiteArgs) -> dict[str, Any]:
    return cap_result(svc.webrebuild.task(a.id))


def run_webrebuild_start(svc: Services, a: WebStartArgs) -> dict[str, Any]:
    urls = [u.model_dump() for u in a.urls]
    if a.dry_run:
        return cap_result(svc.webrebuild.plan(models=a.models, task_ids=a.sites, urls=urls, prices=a.prices, settings=a.settings))
    card = svc.webrebuild.start(models=a.models, task_ids=a.sites, urls=urls, prices=a.prices, settings=a.settings, label=a.label,
                                source="ui" if _from_ui() else "assistant", caller=_CALLER.get())
    if a.wait_s > 0:
        entry = svc.webrebuild.threads.get(card["id"])
        if entry is not None:
            entry[0].join(a.wait_s)
        card = svc.webrebuild.card(svc.web_store.run(card["id"]))
        if card["state"] in ("queued", "running"):
            return cap_result({"run": card, "still_running": True})
    return cap_result({"run": card})


def run_webrebuild_status(svc: Services, a: WebRunRef) -> dict[str, Any]:
    run = _web_run(svc, a.run)
    return cap_result({"run": svc.webrebuild.card(run), "so_far": run.get("summary") or svc.webrebuild.summary(run["id"])})


def run_webrebuild_result(svc: Services, a: WebRunRef) -> dict[str, Any]:
    return cap_result(svc.webrebuild.result(_web_run(svc, a.run)["id"]))


def run_webrebuild_item(svc: Services, a: WebItemArgs) -> dict[str, Any]:
    run = _web_run(svc, a.run)
    return cap_result(svc.webrebuild.item_detail(run["id"], a.site, _web_slot(run, a.model)))


def run_webrebuild_code(svc: Services, a: WebCodeArgs) -> dict[str, Any]:
    run = _web_run(svc, a.run)
    return cap_result(svc.webrebuild.code(run["id"], a.site, _web_slot(run, a.model), a.path))


def run_webrebuild_cancel(svc: Services, a: WebRunRef) -> dict[str, Any]:
    return svc.webrebuild.cancel(_web_run(svc, a.run)["id"])


def run_webrebuild_list(svc: Services, a: WebListArgs) -> dict[str, Any]:
    rows = svc.web_store.runs(limit=a.limit)
    return cap_result({"runs": [svc.webrebuild.card(r) | ({"summary": r["summary"]} if r.get("summary") else {}) for r in rows], "count": len(rows)})


def run_webrebuild_delete(svc: Services, a: WebDeleteArgs) -> dict[str, Any]:
    if not a.confirm:
        raise ValueError("Deleting a run needs confirm=true.")
    return svc.webrebuild.delete(_web_run(svc, a.run)["id"])


def run_webrebuild_score(svc: Services, a: WebScoreArgs) -> dict[str, Any]:
    return cap_result(svc.webrebuild.score_sites(reference=a.reference, candidate=a.candidate, cases=a.cases or None, routes=a.routes or None,
                                                 widths=a.widths or None, threshold=a.threshold))


def run_webrebuild_websitebench(svc: Services, a: WebsiteBenchArgs) -> dict[str, Any]:
    from .webrebuild import websitebench
    if a.action == "import":
        return cap_result(websitebench.import_public(svc.webrebuild.root, tasks=a.tasks, every=a.every))
    if a.action == "instruction":
        if not a.tasks:
            raise ValueError("instruction needs a task id in tasks.")
        return cap_result(websitebench.instruction(svc.webrebuild.root, a.tasks[0]))
    return cap_result(websitebench.listing(svc.webrebuild.root, query=a.query))


def run_langbench_task(_svc: Services, a: LangbenchTaskArgs) -> dict[str, Any]:
    from .langbench import LANGS, TYPOLOGY, SPECS_BY_ID, localize, public
    from .langbench.canon import CANON
    out: dict[str, Any] = {"langs": list(LANGS), "typology": TYPOLOGY}
    if a.canonical:
        out["canonical"] = {kind: {key: {lang: entry[lang] for lang in LANGS} for key, entry in table.items()} for kind, table in CANON.items()}
    if not a.task:
        out["tasks"] = [public(i) for i in SPECS_BY_ID]
        return cap_result(out)
    if a.task not in SPECS_BY_ID:
        raise GaltonError("not_found", "hb_no_task_lang", task=a.task, options=", ".join(SPECS_BY_ID))
    versions = {}
    for lang in LANGS:
        t = localize(a.task, lang)
        versions[lang] = {"prompt": t["prompt"], "tools": {n: {"description": s.description, "parameters": s.parameters} for n, s in t["specs"].items()}, "oracle": [{"tool": n, "args": x} for n, x in t["oracle"]],
                          "final": t["final"], "evidence": t["evidence"]}
    return cap_result(out | {"task": public(a.task), "versions": versions})


def run_langbench_judge(_svc: Services, a: LangbenchJudgeArgs) -> dict[str, Any]:
    from .langbench.judge import arg_language, arg_matches_data, consistency
    if a.argument:
        return {"lang_of_data": a.lang, "votes": arg_language(a.text), "in_language_of_data": arg_matches_data(a.text, a.lang)}
    return consistency(a.text, a.lang)


# ------------------------------------------------------------------ agent bench
def _campaign(svc: Services, ref: str) -> dict[str, Any]:
    if ref:
        return svc.agentbench.store.campaign(ref)
    latest = svc.agentbench.store.latest()
    if latest is None:
        raise GaltonError("not_found", "ab_no_campaigns")
    return latest


def run_agentbench_catalog(svc: Services, _: Empty) -> dict[str, Any]:
    return cap_result(svc.agentbench.catalog())


def run_agentbench_start(svc: Services, a: AgentBenchStartArgs) -> dict[str, Any]:
    if a.dry_run:
        return cap_result({"subsets": svc.agentbench.plan(a.benchmarks)})
    return cap_result(svc.agentbench.start(benchmarks=a.benchmarks, harnesses=a.harnesses, model=a.model, base_url=a.base_url, k=a.k, splits=list(a.splits),
                                           label=a.label, name=a.adopt, launch=not a.adopt, slots=a.slots or None,
                                           source="ui" if _from_ui() else "assistant", caller=_CALLER.get()))


def run_agentbench_status(svc: Services, a: AgentBenchRef) -> dict[str, Any]:
    return cap_result({"campaign": svc.agentbench.card(_campaign(svc, a.campaign))})


def run_agentbench_result(svc: Services, a: AgentBenchResultArgs) -> dict[str, Any]:
    return cap_result(svc.agentbench.result(_campaign(svc, a.campaign)["id"], split=a.split, focus=a.focus))


def run_agentbench_cell(svc: Services, a: AgentBenchCellArgs) -> dict[str, Any]:
    return cap_result(svc.agentbench.cell(_campaign(svc, a.campaign)["id"], a.benchmark, a.harness))


def run_agentbench_trial(svc: Services, a: AgentBenchTrialArgs) -> dict[str, Any]:
    return cap_result(svc.agentbench.trial(a.trial, limit=a.limit))


def run_agentbench_cancel(svc: Services, a: AgentBenchRef) -> dict[str, Any]:
    return svc.agentbench.cancel(_campaign(svc, a.campaign)["id"])


def run_agentbench_sync(svc: Services, a: AgentBenchRef) -> dict[str, Any]:
    row = _campaign(svc, a.campaign)
    return {"campaign": row["id"], "trials_read": svc.agentbench.sync(row["id"])}


def run_agentbench_list(svc: Services, a: AgentBenchListArgs) -> dict[str, Any]:
    rows = svc.agentbench.campaigns(limit=a.limit)
    return cap_result({"campaigns": rows, "count": len(rows)})


# ------------------------------------------------------------------ tournament
def run_tournament_table(svc: Services, a: TournamentTableArgs) -> dict[str, Any]:
    from .tournament.report import facts
    data = svc.tournament.table()
    if not (a.grid or _from_ui()):
        data.pop("grid")
    return cap_result({"report": facts(data, a.lang), **data})


def run_tournament_duel(svc: Services, a: TournamentDuelArgs) -> dict[str, Any]:
    return cap_result(svc.tournament.duel(a.duel))


def run_tournament_note_remove(svc: Services, a: TournamentNoteRemoveArgs) -> dict[str, Any]:
    _confirm(a.confirm, f"note {a.id}")
    return svc.tournament.note_remove(a.id)


# ================================================================================ catalogue
class LogitTargetsMixin(BaseModel):
    targets: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=6, description="Who answers. A running chat-completions server that returns logprobs (a model id or name, or {kind: 'server', url, model}: llama.cpp server, "
                                                                                                   "vLLM, a recent Ollama) or a local Hugging Face model {kind: 'hf', base_path, adapter_path?}. An hf target with an adapter gives two result sets, the base model "
                                                                                                   "and the base model with the adapter, from one load. Deltas are always the later sets against the first.")


class LogitRunArgs(LogitTargetsMixin):
    rubric: list[dict[str, Any]] = Field(..., min_length=1, max_length=40, description="Questions {id, type: choice|score, instructions, options?, min?, max?, anchors?}. A choice lists its option texts "
                                                                                       "(read as the labels A, B, C...). A score is a single digit scale, default 0..9 (min 0 or more, max 9 or less); anchors {\"0\": \"text\"} describe digits.")
    items: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=200, description="What is judged: shared contexts, each a text or {id, context}. Every question is asked about every context.")
    label: str = Field("", max_length=120)
    dry_run: bool = Field(False, description="Check the rubric, resolve the targets and show the labels and the number of questions; ask nothing.")
    detail: bool = Field(False, description="Include every item's answers (chosen option, distribution, expected score, log-probabilities). Off: only the totals per question and the deltas.")


class LogitResultArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id (lj_…). Empty: the latest logit-judge run.")
    detail: bool = Field(False, description="Include every item's answers, not only the totals per question and the deltas.")


class LogitProbeArgs(LogitTargetsMixin):
    targets: list[Union[str, dict[str, Any]]] = Field(..., min_length=1, max_length=6, description="Servers to test: a model id or name, or {kind: 'server', url, model}.")


class LogitCancelArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id (lj_…). Empty: every running logit-judge run.")


class LogitListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class LogitDeleteArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60, description="Run id (lj_…) of a logit-judge run that has finished, failed or been cancelled.")
    confirm: bool = False


def _logit_slim(payload: dict[str, Any], detail: bool) -> dict[str, Any]:
    if detail:
        return payload
    out = dict(payload)
    out["sets"] = [{k: v for k, v in s.items() if k != "items"} for s in payload.get("sets", [])]
    return out


def run_logit_judge_run(svc: Services, a: LogitRunArgs) -> dict[str, Any]:
    if a.dry_run:
        return cap_result(svc.logit.plan(a.rubric, a.items, a.targets))
    out = svc.logit.run(a.rubric, a.items, a.targets, label=a.label, source="ui" if _from_ui() else "assistant", caller=_CALLER.get())
    return cap_result(_logit_slim(out, a.detail or _from_ui()))


def run_logit_judge_result(svc: Services, a: LogitResultArgs) -> dict[str, Any]:
    return cap_result(_logit_slim(svc.logit.result(a.run), a.detail or _from_ui()))


def run_logit_judge_list(svc: Services, a: LogitListArgs) -> dict[str, Any]:
    return cap_result(svc.logit.list(a.limit))


def run_logit_judge_probe(svc: Services, a: LogitProbeArgs) -> dict[str, Any]:
    return cap_result({"servers": [svc.logit.probe(t) for t in a.targets]})


def run_logit_judge_cancel(svc: Services, a: LogitCancelArgs) -> dict[str, Any]:
    return svc.logit.cancel(a.run)


def run_logit_judge_delete(svc: Services, a: LogitDeleteArgs) -> dict[str, Any]:
    card = svc.logit.result(a.run)["run"]                     # lj_no_run for an unknown id or a run of another kind
    _confirm(a.confirm, f"the logit-judge run {card['id']} ({card['label']})")
    return svc.logit.delete(card["id"])


# ---------------------------------------------------------------------------- yes/no predictors on known answers
class VerdictCompareArgs(BaseModel):
    cases: list[dict[str, Any]] = Field(..., min_length=1, description="Known answers: [{id, y: 1|0, group (cases that go together), label (e.g. repository), part: 'valid'|'test', doubt: true when the answer is not trusted}].")
    systems: list[dict[str, Any]] = Field(..., min_length=1, description="What each predictor said before knowing: [{name, scores: {case id: probability of y=1}}].")
    baseline: str = Field("", max_length=80, description="System the others are compared with; the first one when empty.")
    precision: Optional[float] = Field(None, gt=0, lt=1, description="Choose each threshold on validation to reach this precision; best F1 when empty.")
    label: str = Field("", max_length=120)
    detail: bool = Field(False, description="Add the figures per label and the calibration of every system (long).")


class VerdictResultArgs(BaseModel):
    run: str = Field("", max_length=60, description="Run id (vb_…); the latest when empty.")
    detail: bool = Field(False, description="Add the figures per label and the calibration of every system (long).")


class VerdictListArgs(BaseModel):
    limit: int = Field(15, ge=1, le=100)


class VerdictDeleteArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=60)
    confirm: bool = False


def run_verdict_compare(svc: Services, a: VerdictCompareArgs) -> dict[str, Any]:
    out = svc.verdicts.run(a.cases, a.systems, label=a.label, baseline=a.baseline, precision=a.precision, source=_source(), caller=_CALLER.get())
    return out if a.detail or _from_ui() else brief_verdicts(out)


def run_verdict_result(svc: Services, a: VerdictResultArgs) -> dict[str, Any]:
    out = svc.verdicts.result(a.run)
    return out if a.detail or _from_ui() else brief_verdicts(out)


def run_verdict_list(svc: Services, a: VerdictListArgs) -> dict[str, Any]:
    return svc.verdicts.list(a.limit)


def run_verdict_delete(svc: Services, a: VerdictDeleteArgs) -> dict[str, Any]:
    card = svc.verdicts.result(a.run)["run"]
    _confirm(a.confirm, f"the verdict comparison {card['id']} ({card['label']})")
    return svc.verdicts.delete(card["id"])


# ---------------------------------------------------------------------------- suit evaluation (suits of Darwin's Hoard)
class SuitCaseArg(BaseModel):
    id: str = Field("", max_length=60, description="Case id; default k1, k2... by position.")
    title: str = Field("", max_length=200)
    input: Any = Field("", description="What the arms are given for this case (text or an object): kept for the people who run it.")
    used_for_building: bool = Field(False, description="True when the candidate improvement was built or tuned on this case: it is then left out of the score.")
    checks: list[dict[str, Any]] = Field(..., min_length=1, description=(
        "Acceptance checks, all must pass. {kind: file_exists, path, min_bytes?} | {kind: json_schema, path, schema} | "
        "{kind: numeric, path + pointer or value, expected, tolerance, relative?} | {kind: regex, pattern, path or target: answer, flags?, min_matches?, max_matches?, forbid?} | "
        "{kind: judge, rubric} (its verdict is handed in with the record). Each may carry an id."))
    notes: str = Field("", max_length=1000)


class SuitCandidateArg(BaseModel):
    description: str = Field("", max_length=2000, description="What the improvement changes.")
    built_from_cases: list[str] = Field(default_factory=list, description="Ids of the cases used to build or tune it: excluded from the score.")


class SuitEvalDefineArgs(BaseModel):
    id: str = Field("", max_length=80, description="Empty: a new evaluation. An existing id replaces its definition (cases with results cannot be removed).")
    suit: str = Field(..., min_length=3, max_length=64, description="Slug of the suit in Darwin's Hoard, e.g. repository-intake.")
    name: str = Field("", max_length=200)
    cases: list[SuitCaseArg] = Field(..., min_length=1, max_length=200)
    candidate: Optional[SuitCandidateArg] = None
    notes: str = Field("", max_length=2000)


class SuitEvalRef(BaseModel):
    id: str = Field(..., min_length=1, max_length=80, description="Evaluation id (se_…).")


class SuitEvalListArgs(BaseModel):
    suit: str = Field("", max_length=64, description="Only the evaluations of this suit.")


class SuitEvalRecordArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=80, description="Evaluation id.")
    case: str = Field(..., min_length=1, max_length=60)
    arm: Literal["generic", "current", "candidate"] = Field(..., description="generic: plain tools. current: the suit as it is. candidate: the improvement under test.")
    run: int = Field(1, ge=1, le=100, description="Repetition number when the same case and arm are run more than once (averaged per case).")
    deliverable: str = Field("", max_length=1000, description="Folder with what the arm produced; the file, JSON and number checks read it (never outside it).")
    answer: Optional[str] = Field(None, max_length=1_000_000, description="The arm's text answer, for regex checks with target answer.")
    values: Optional[dict[str, float]] = Field(None, description="Numbers for numeric checks that use value: <name>.")
    judgements: Optional[dict[str, dict[str, Any]]] = Field(None, description="Verdicts of judge checks by check id: {ok: bool, score?, judge?, note?}. From a judge model, the logit judge or a person.")
    correction_minutes: Optional[float] = Field(None, ge=0, le=100_000, description="Minutes a person spent correcting the deliverable. Entered by a person; leave out when unknown.")
    total_time_s: Optional[float] = Field(None, ge=0, le=10_000_000, description="Total time of the run in seconds.")
    defects: Optional[int] = Field(None, ge=0, le=100_000, description="Defects found. Left out: counted from the failed checks.")
    tokens: Optional[int] = Field(None, ge=0, le=1_000_000_000, description="Tokens used, when the harness reports them.")
    notes: Optional[str] = Field(None, max_length=2000)


class SuitEvalCheckArgs(BaseModel):
    checks: list[dict[str, Any]] = Field(..., min_length=1, description="Same shape as the checks of a case.")
    deliverable: str = Field("", max_length=1000)
    answer: str = Field("", max_length=1_000_000)
    values: Optional[dict[str, float]] = None
    judgements: Optional[dict[str, dict[str, Any]]] = None


class SuitEvalExportArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=80)
    mode: Literal["auto", "api", "file"] = Field("auto", description="auto: Darwin's API if it answers, otherwise a JSON file. api: only the API. file: only a file.")
    url: str = Field("", max_length=300, description="Darwin's base URL; default the setting suiteval.darwin_url.")


class SuitLibraryArgs(BaseModel):
    """No arguments: Darwin's address is the setting suiteval.darwin_url."""


class SuitEvalDeleteArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=80)
    confirm: bool = False


def run_suit_eval_define(s: Services, a: SuitEvalDefineArgs) -> dict[str, Any]:
    return s.suiteval.define(**a.model_dump())


def run_suit_eval_delete(s: Services, a: SuitEvalDeleteArgs) -> dict[str, Any]:
    _confirm(a.confirm, "this suit evaluation and its results")
    return s.suiteval.delete(a.id)


# ---------------------------------------------------------------------------- RAG pipeline bench (a pipeline measured piece by piece)
RAG_PIPELINE_HELP = (
    "The pipeline to evaluate. {kind: builtin}: this bench's own plain pipeline over the documents of the case set: retriever (bm25 | random | none), "
    "chunk_chars and chunk_overlap (fragment size), depth (passages retrieved, default 10), reranker (none | overlap | model | reverse | random), top_k "
    "(passages given to the generator, default 3), generator (model | extractive | no_context) and model (a running server model). random, none, reverse "
    "and no_context are broken pieces, to check the attribution. {kind: faustus}: the document RAG of a running Faustus: url (default the setting "
    "faustus.url), source (documents | brain), depth, answer (faustus: its own model answers; model: the generator given here). {kind: http}: any pipeline "
    "behind one request: url, method, headers, body (with {question} and {k}), passages_path, answer_path and optionally ranked_path, context_path, "
    "text_field, id_field, doc_field, score_field, top_k; give model to write the answer here when the pipeline only retrieves.")


class RagDocArg(BaseModel):
    name: str = Field("", max_length=200, description="File or document name; reference passages can name it.")
    text: str = Field(..., min_length=1, max_length=400_000)


class RagPassageArg(BaseModel):
    text: str = Field("", max_length=4000, description="The text that answers the question (best: one or two sentences, copied from the document).")
    doc: str = Field("", max_length=300, description="Name of its document; alone it matches any passage of that document.")
    id: str = Field("", max_length=200, description="Passage id, when the pipeline reports the same ids.")


class RagCaseArg(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    expected: str = Field("", max_length=4000, description="The expected answer.")
    passages: list[RagPassageArg] = Field(default_factory=list, max_length=20, description="Reference passages: what must be retrieved to answer.")
    answerable: bool = Field(True, description="False: the documents cannot answer it, so the right answer is to say so.")
    require: Literal["all", "any"] = Field("all", description="all: every reference passage is needed. any: one is enough.")
    status: Literal["proposed", "accepted", "rejected"] = "accepted"
    notes: str = Field("", max_length=1000)


class RagSetSaveArgs(BaseModel):
    id: str = Field("", max_length=80, description="Empty: a new set. An existing id (or name): documents and cases are added to it.")
    name: str = Field("", max_length=120)
    description: str = Field("", max_length=1000)
    documents: list[Union[str, RagDocArg]] = Field(default_factory=list, max_length=300, description="The corpus: texts or {name, text}.")
    paths: list[str] = Field(default_factory=list, max_length=50, description="Absolute paths of text files or folders (txt, md, csv, json, html...) to read as documents.")
    cases: list[RagCaseArg] = Field(default_factory=list, max_length=500)
    replace_documents: bool = Field(False, description="Replace the documents of an existing set instead of adding to them.")


class RagSetGetArgs(BaseModel):
    set: str = Field(..., min_length=1, max_length=120, description="Set id (rs_…) or name.")
    status: Literal["", "proposed", "accepted", "rejected"] = Field("", description="Only the cases in this state.")
    with_text: bool = Field(False, description="Include the full text of the documents.")


class RagSetDeleteArgs(BaseModel):
    set: str = Field(..., min_length=1, max_length=120)
    confirm: bool = False


class RagCaseSaveArgs(BaseModel):
    set: str = Field("", max_length=120, description="The set a new case goes into.")
    id: str = Field("", max_length=80, description="Case id (rk_…) to change; empty adds a case.")
    question: Optional[str] = Field(None, max_length=2000)
    expected: Optional[str] = Field(None, max_length=4000)
    passages: Optional[list[RagPassageArg]] = Field(None, max_length=20)
    answerable: Optional[bool] = None
    require: Optional[Literal["all", "any"]] = None
    status: Optional[Literal["proposed", "accepted", "rejected"]] = Field(None, description="Review state: only accepted cases are evaluated.")
    notes: Optional[str] = Field(None, max_length=1000)


class RagCasesReviewArgs(BaseModel):
    set: str = Field(..., min_length=1, max_length=120)
    status: Literal["proposed", "accepted", "rejected"]
    ids: list[str] = Field(default_factory=list, max_length=500)
    all_proposed: bool = Field(False, description="Apply to every proposed case of the set.")


class RagCaseRemoveArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=80)
    confirm: bool = False


class RagCasesGenerateArgs(BaseModel):
    set: str = Field(..., min_length=1, max_length=120)
    model: Union[str, dict[str, Any]] = Field(..., description="The model that writes the cases: a running server model (id or name) or {kind: server, url, model}.")
    n: int = Field(10, ge=1, le=100, description="Answerable cases to propose.")
    per_fragment: int = Field(1, ge=1, le=3, description="Questions asked per document fragment.")
    unanswerable: int = Field(0, ge=0, le=30, description="Also propose this many questions the passage does not answer (to measure abstention). A person must check that no other document answers them.")
    chunk_chars: int = Field(900, ge=300, le=4000, description="Size of the fragments the model reads.")
    seed: int = Field(0, ge=0, le=1_000_000, description="Which fragments are picked.")


class RagProbeArgs(BaseModel):
    pipeline: dict[str, Any] = Field(..., description=RAG_PIPELINE_HELP)
    question: str = Field(..., min_length=1, max_length=2000)
    set: str = Field("", max_length=120, description="The case set whose documents a builtin pipeline uses.")


class RagRunStartArgs(BaseModel):
    set: str = Field(..., min_length=1, max_length=120)
    pipeline: dict[str, Any] = Field(..., description=RAG_PIPELINE_HELP)
    judge: Union[str, dict[str, Any]] = Field("", description="The model that judges the answers (a running server). Empty: the setting judge.contestant; without one, word overlap.")
    judge_mode: Literal["auto", "logit", "model", "lexical"] = Field("auto", description=(
        "logit: the logit judge (scores read from next-token probabilities; the server must return logprobs). model: a generated JSON verdict. "
        "lexical: word overlap, no model. auto: the first that works, in that order."))
    ks: Optional[list[int]] = Field(None, max_length=6, description="Cut-offs for recall@k and nDCG@k. Default 1, 3, 5, 10.")
    match_threshold: Optional[float] = Field(None, ge=0.3, le=1.0, description="Share of a reference passage's content words a retrieved passage must hold to count as it. Default 0.7.")
    faithful_min: Optional[float] = Field(None, ge=0.0, le=1.0, description="Faithfulness below this is an invented answer. Default 0.6.")
    coverage_min: Optional[float] = Field(None, ge=0.0, le=1.0, description="Coverage of the expected answer below this is an incomplete answer. Default 0.6.")
    parallel: Optional[int] = Field(None, ge=1, le=8, description="Cases asked at the same time. Default 4.")
    label: str = Field("", max_length=160)
    include_proposed: bool = Field(False, description="Also run the cases nobody has reviewed yet.")
    limit: int = Field(0, ge=0, le=500, description="Only the first N cases (0: all).")
    wait_s: float = Field(0, ge=0, le=600, description="Wait this long for the run to finish before answering; it keeps going afterwards.")


class RagRunRef(BaseModel):
    run: str = Field(..., min_length=1, max_length=80, description="Run id (rr_…).")


class RagRunResultArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=80)
    case: str = Field("", max_length=80, description="A case id: its whole trace (retrieved passages with the reference ones marked, order after the reranker, passages given to the generator, answer, scores).")
    only_failed: bool = Field(False, description="List only the failed cases.")


class RagRunListArgs(BaseModel):
    set: str = Field("", max_length=120)
    limit: int = Field(30, ge=1, le=200)


class RagRunDeleteArgs(BaseModel):
    run: str = Field(..., min_length=1, max_length=80)
    confirm: bool = False


class RagCompareArgs(BaseModel):
    a: str = Field(..., min_length=1, max_length=80, description="The baseline run.")
    b: str = Field(..., min_length=1, max_length=80, description="The run compared with it (another fragment size, with a reranker, another model...).")


def run_rag_set_save(s: Services, a: RagSetSaveArgs) -> dict[str, Any]:
    return cap_result(s.ragbench.set_save(**a.model_dump()))


def run_rag_set_delete(s: Services, a: RagSetDeleteArgs) -> dict[str, Any]:
    card = s.ragbench.set_get(a.set)["set"]
    _confirm(a.confirm, f"the case set {card['name']} with its {sum(card['cases'].values())} case(s) and {card['runs']} run(s)")
    return s.ragbench.set_delete(card["id"])


def run_rag_case_remove(s: Services, a: RagCaseRemoveArgs) -> dict[str, Any]:
    _confirm(a.confirm, f"the case {a.id}")
    return s.ragbench.case_remove(a.id)


def run_rag_run_start(s: Services, a: RagRunStartArgs) -> dict[str, Any]:
    settings = {k: getattr(a, k) for k in ("judge_mode", "ks", "match_threshold", "faithful_min", "coverage_min", "parallel")}
    return cap_result(s.ragbench.run_start(set=a.set, pipeline=a.pipeline, judge=a.judge, settings=settings, label=a.label, include_proposed=a.include_proposed,
                                           limit=a.limit, source=_source(), caller=_CALLER.get(), wait_s=a.wait_s))


def run_rag_run_delete(s: Services, a: RagRunDeleteArgs) -> dict[str, Any]:
    card = s.ragbench.status(a.run)["run"]
    _confirm(a.confirm, f"the RAG run {card['id']} ({card['label']})")
    return s.ragbench.delete(card["id"])



TOOLS: list[Tool] = [
    Tool("galton_overview", _d("Models, routing table, running run, notices, GPUs and next steps. Estado general del banco de pruebas.",
                               "Start here: what was measured, what is new or stale, what the routing table says, whether a run is in progress.",
                               "resumen, qué modelos tengo, qué modelo uso, mediciones, pruebas, novedades, regresiones"), Empty, ann(True), run_overview),
    Tool("galton_status", _d("Health: scheduler, watch, llama-server, GPUs, settings. Estado de Galton.", synonyms="configuración, planificador, vigilancia, ajustes, servidor llama.cpp"),
         Empty, ann(True), run_status_all),
    Tool("models_list", _d("List models (servers, Ollama, GGUF files) with measured/stale flags. Lista de modelos.",
                           "Filter by text, kind, vision, enabled, measured (never/stale/fresh).", "qué modelos hay, instalados, cuáles no he medido, cuantizaciones, visión"),
         ModelsListArgs, ann(True), run_models_list),
    Tool("models_refresh", _d("Rediscover models: Ollama, llama-server ports, GGUF folders. Buscar modelos nuevos.",
                              "Detects new models, changed files (stale results), models that disappeared and servers that now serve another model (the old entry is marked not served, never deleted).", "escanear, actualizar lista, detectar modelos, descubrir"),
         Empty, ann(False, idempotent=True, open_world=True), run_models_refresh),
    Tool("model_get", _d("One model: aliases, metadata, where it would run, scores, speed, memory. Detalle de un modelo.",
                         synonyms="cuánto ocupa, qué tal rinde, alias, nombres, cuántos tokens por segundo"), ModelRef, ann(True), run_model_get),
    Tool("model_add", _d("Register a server URL or a GGUF file to measure. Añadir un modelo.",
                         "A GGUF is run by Galton with its own llama-server on an allowed GPU; a server is called as it is. Remote endpoints stay off until remote_ok.",
                         "añadir servidor, añadir gguf, endpoint, ruta del modelo"), ModelAddArgs, ann(False, idempotent=True, open_world=True), run_model_add),
    Tool("model_update", _d("Enable or disable a model, rename it, add aliases, allow a remote endpoint. Editar un modelo.",
                            synonyms="activar, desactivar, renombrar, alias, permitir remoto, proyector de visión"), ModelUpdateArgs, ann(False, idempotent=True), run_model_update),
    Tool("model_remove", _d("Remove a model and its stored results (confirm=true). Quitar un modelo.", "Installed models come back on the next refresh; disabling is the gentle way.",
                            "borrar modelo, eliminar"), ModelRemoveArgs, ann(False, destructive=True), run_model_remove),
    Tool("suites_list", _d("List test suites with category and case count. Lista de suites de pruebas.",
                           "Built-in: escritura-es, razonamiento, matematicas, codigo-python, extraccion, herramientas, instrucciones, contexto-largo, rag-citas, vision, traduccion, resumen, rapida.",
                           "baterías, conjuntos de pruebas, benchmarks, tests"), SuitesListArgs, ann(True), run_suites_list),
    Tool("suite_get", _d("One suite with its cases (prompt preview, checker, weight). Detalle de una suite.", synonyms="casos, preguntas, pruebas de una suite"),
         SuiteGetArgs, ann(True), run_suite_get),
    Tool("case_get", _d("One case in full: prompt, tools, checker, reference answer, result count. Detalle de un caso.", synonyms="ver caso, pregunta completa, respuesta esperada"),
         CaseGetArgs, ann(True), run_case_get),
    Tool("suite_create", _d("Create your own suite, optionally with cases. Crear una suite propia.", "Categories other than custom feed the routing table once measured.",
                            "nueva suite, mis pruebas, conjunto propio"), SuiteCreateArgs, ann(False, idempotent=False), run_suite_create),
    Tool("suite_update", _d("Rename or change the description, category or answer length of your suite. Editar suite.", synonyms="renombrar suite, cambiar categoría"),
         SuiteUpdateArgs, ann(False, idempotent=True), run_suite_update),
    Tool("suite_duplicate", _d("Copy any suite (also a built-in one) into an editable suite of your own. Duplicar una suite.", synonyms="copiar suite, partir de una suite"),
         SuiteDuplicateArgs, ann(False, idempotent=False), run_suite_duplicate),
    Tool("suite_remove", _d("Delete one of your suites and its cases (confirm=true). Borrar suite propia.", synonyms="eliminar suite"),
         SuiteRemoveArgs, ann(False, destructive=True), run_suite_remove),
    Tool("case_add", _d("Add a case (prompt + expected answer or checker) to your suite. Añadir un caso de prueba.",
                        "Save a case from a conversation when the user asks: the prompt, what a right answer contains, and how to check it.",
                        "guardar esta pregunta, nuevo caso, prueba propia, respuesta esperada, comprobador"), CaseAddArgs, ann(False, idempotent=False), run_case_add),
    Tool("case_update", _d("Change a case of your suite: prompt, expected answer, checker, weight. Editar un caso.",
                           "If the task changed, earlier results measured the old version (forget_results deletes them).", "corregir caso, cambiar respuesta esperada, peso"),
         CaseUpdateArgs, ann(False, idempotent=True), run_case_update),
    Tool("case_remove", _d("Delete a case of your suite (confirm=true). Borrar un caso.", synonyms="eliminar caso, quitar pregunta"),
         CaseRemoveArgs, ann(False, destructive=True), run_case_remove),
    Tool("cases_import", _d("Import cases from JSONL or CSV text or an absolute path. Importar casos.",
                            "Columns: prompt (required), title, system, expected, checker (full object or exact:/contains:/number:/regex:/choice:/judge: shorthand), weight, tags, notes.",
                            "cargar preguntas, csv, jsonl, importar pruebas"), CasesImportArgs, ann(False, idempotent=False), run_cases_import),
    Tool("benchmark_import", _d("Import IFMTBench (instruction-following translation) as your suite. Importar benchmark de traducción.",
                                "Downloads the data from a pinned commit into the data folder, checks its SHA-256 and builds a seeded stratified sample (default 30 per constraint type plus 30 multi-constraint). "
                                "Glossary rule, layout, structured data and code/tag checks are exact; style, context and a glossary the rule rejects use the judge model (settings judge.contestant) "
                                "and stay pending without one. Data CC BY 4.0, scoring ported from the benchmark's Apache-2.0 code.",
                                "traducción, glosario, terminología, formato, benchmark externo, seguir instrucciones al traducir, estilo, etiquetas, código"),
         BenchmarkImportArgs, ann(False, idempotent=False, open_world=True), run_benchmark_import, timeout_s=BRIDGE_WAIT_S),
    Tool("case_try", _d("Run one case (saved or draft) on one model and show answer + checker detail. Probar un caso.",
                        "Nothing is stored. Uses the same session rules as a run (leases, allowed GPUs).", "probar con, prueba rápida, ver qué responde, depurar un comprobador"),
         CaseTryArgs, ann(False, idempotent=False, open_world=True), run_case_try),
    Tool("escalation_start", _d("Study whether a model's uncertainty predicts its errors: when to escalate. Señal de escalado.",
                                "Asks the model once at temperature 0 and k times sampled per rule-checked case, groups the samples by normalised answer "
                                "and uses their semantic entropy (0 all agree, 1 all differ) as the signal. Returns the study id at once; escalation_get "
                                "shows progress, AUROC of the signal against failures and, per threshold, the share escalated, failures caught and "
                                "accuracy of what stays on the small model, with a suggested threshold. Saved in <data>/escalation.",
                                "entropía semántica, incertidumbre, cuándo pasar al modelo grande, escalar, enrutado por confianza, modelo pequeño, cascada"),
         EscalationStartArgs, ann(False, idempotent=False, open_world=True),
         lambda svc, a: svc.escalation.start(a.model, a.suites, k=a.k, temperature=a.temperature, limit=a.limit, max_tokens=a.max_tokens)),
    Tool("escalation_get", _d("Escalation-signal studies: list, one with its cases and thresholds, cancel or delete. Estudios de escalado.",
                              "Without id lists the studies; with id returns its state, summary (auroc, accuracy, thresholds, suggested) and cases "
                              "(answer kept, passed, signal, groups, majority share).", "umbral de escalado, resultado del estudio, entropía por caso"),
         EscalationGetArgs, ann(False, idempotent=False), run_escalation_get),
    Tool("checkers_list", _d("Every checker type with what it checks and its fields. Lista de comprobadores.",
                             "Includes the RAG triad: faithfulness (claims supported by the context), answer_relevance and similar (ROUGE-L / word F1, no model).",
                             "tipos de comprobador, alucinación, fidelidad al contexto, relevancia, similitud, rouge"),
         Empty, ann(True), run_checkers_list),
    Tool("answer_check", _d("Check an answer you already have with any checker; no model is asked. Comprobar una respuesta.",
                            "For answers from another app, a log or a person: faithfulness to a context (hallucination), relevance to the question, similarity "
                            "to a reference, or any other checker. Checkers that need the judge use settings judge.contestant. Nothing is stored.",
                            "alucina, se inventa, está fundamentado, responde a la pregunta, se parece a la referencia, evaluar respuesta, groundedness"),
         AnswerCheckArgs, ann(True, open_world=True), run_answer_check, timeout_s=BRIDGE_WAIT_S),
    Tool("run_plan", _d("Preview a run: cases per model, memory, where each would run, problems. Plan de una ejecución.",
                        "Nothing starts. GGUF files run on an allowed GPU under a lease; servers are called as they are.", "qué pasaría, cuánta memoria, dónde correría, dry run"),
         RunSpec, ann(True), run_run_plan),
    Tool("run_start", _d("Start a run: suites x models (ids, names or specs of a file/server). Lanzar una medición.",
                         "Queued on the GPU lane; returns the run id (use wait_s to wait). Another app can pass {kind:'gguf', path} to evaluate a file it just made.",
                         "medir, evaluar, benchmark, probar modelo, ejecutar pruebas, comparar base y afinado"), RunStartArgs, ann(False, idempotent=False, open_world=True), run_run_start, timeout_s=BRIDGE_WAIT_S),
    Tool("run_status", _d("Progress of a run: per model state, cases done, memory, errors. Estado de una ejecución.", synonyms="cómo va, progreso, ejecución en curso"),
         RunRef, ann(True), run_run_status),
    Tool("run_cancel", _d("Cancel a run: the request in flight is dropped, results kept, shared servers untouched. Cancelar ejecución.",
                          "Only a llama-server that Galton started itself for a GGUF file is stopped. A server somebody else runs (llama-server, Ollama, an endpoint) is never stopped, killed or unloaded.",
                          "parar, detener medición"),
         RunRef, ann(False, idempotent=True), run_run_cancel),
    Tool("run_discard", _d("Discard a run's results from all statistics and routes (confirm=true). Descartar una ejecución.",
                           "The run stays in the history with the reason and a discarded badge. Use it when a run measured the wrong thing, for example when the model behind a shared server changed during it. run_restore undoes it.",
                           "anular resultados, invalidar medición, resultados erróneos, ignorar ejecución"),
         RunDiscardArgs, ann(False, idempotent=True), run_run_discard),
    Tool("run_restore", _d("Undo run_discard: the results of the run count again. Restaurar una ejecución descartada.", synonyms="recuperar resultados, volver a contar, deshacer descarte"),
         RunRestoreArgs, ann(False, idempotent=True), run_run_restore),
    Tool("run_resume", _d("Continue an interrupted run, asking only what it did not measure. Continuar donde se quedó.",
                          "For a run that failed (Galton was restarted) or was cancelled and not discarded. Queues a new run with the same suites, models and settings and `continues` set to the earlier one; "
                          "cases already measured on the current version of each model are not asked again, answers still waiting for the judge are graded, and the earlier results keep counting.",
                          "reanudar, retomar, seguir la ejecución, se reinició Galton, terminar lo que falta"),
         RunResumeArgs, ann(False, idempotent=False, open_world=True), run_run_resume),
    Tool("runs_list", _d("Recent runs with state and progress. Historial de ejecuciones.", synonyms="mediciones anteriores, cola"), RunsListArgs, ann(True), run_runs_list),
    Tool("run_results", _d("Per-case results of a run: answer, score, checker detail, timing. Resultados de una ejecución.",
                           "Filter by model, suite, case, failed/passed. Answers are untrusted text.", "qué falló, respuestas, por qué suspendió, detalle por caso"),
         RunResultsArgs, ann(True), run_run_results),
    Tool("run_results_export", _d("Prepare stored results as CSV and JSON text. Descargar resultados guardados.",
                                  "All selected rows, not the table's last 600. No answers, reasoning or tool calls. only_failed matches the run page (not passed and not skipped), including pending/unavailable. "
                                  "Both texts share one collection read during the stated interval, not an atomic/final snapshot of a live run. CSV null is empty; JSON retains types and integer digits. "
                                  "The normal assistant context cap still applies; use the uncapped UI for a complete large download.",
                                  "exportar evaluación, descargar tabla, métricas por caso, csv, json"),
         RunResultsExportArgs, ann(True), run_run_results_export),
    Tool("run_report_targets", _d("Find projects and previous evaluation reports. Buscar destinos del informe.",
                                  "Lists projects available to this app and reports already linked to the run.",
                                  "proyectos, informes de evaluación, archivos"),
         RunRef, ann(True), run_report_targets),
    Tool("run_report_save", _d("Save an evaluation report in a family project. Guardar informe en un proyecto.",
                               "Uploads a Markdown summary, registers the file and links it to the saved run.",
                               "enviar informe, guardar evaluación, crear nota técnica"),
         RunReportArgs, ann(False, idempotent=True), run_report_save),
    Tool("run_regression_suite", _d("Create a regression suite from scored failures. Crear una suite de regresión.",
                                    "Copies the current saved cases once each, including their checkers and references. "
                                    "Excludes execution errors, discarded runs, skipped cases and cases still waiting for a judge. "
                                    "Returns a null suite when no saved case qualifies.",
                                    "suite de regresión, repetir fallos, casos suspendidos"),
         RunRegressionSuiteArgs, ann(False, idempotent=False), run_run_regression_suite),
    Tool("galton_run", _d("Measure these models now (quick suite by default). Medir estos modelos ahora.",
                          "Names Galton has not seen yet trigger one rediscovery; names still unknown are listed in not_found. Same run as run_start, simpler arguments.",
                          "medir modelo recién publicado, probar este modelo, benchmark rápido de modelos"), GaltonRunArgs, ann(False, idempotent=False, open_world=True), run_galton_run, timeout_s=BRIDGE_WAIT_S),
    Tool("measure_new", _d("Run the quick suite on every model that is new or changed. Medir lo nuevo.", synonyms="medir novedades, modelos sin medir, re-medir cambiados"),
         MeasureNewArgs, ann(False, idempotent=True, open_world=True), run_measure_new),
    Tool("judge_run", _d("Grade the answers that waited for the judge model. Pasar el juez a lo pendiente.", "Needs settings judge.contestant.", "calificar respuestas abiertas, juez"),
         Empty, ann(False, idempotent=True), run_judge, timeout_s=BRIDGE_WAIT_S),
    Tool("leaderboard", _d("Ranking by category or suite with 95 % intervals, speed and memory. Clasificación de modelos.",
                           "Ranked by the lower bound of the interval; stale results are not ranked; fits_16gb tells whether it fits one 16 GB GPU; truncated counts answers cut off by the token budget and warnings say when that makes a score understate the model.",
                           "mejor modelo, ranking, tabla, puntuaciones, qué modelo es mejor en código"), LeaderboardArgs, ann(True), run_leaderboard),
    Tool("compare", _d("Paired comparison of two models: wins/losses, McNemar, bootstrap, verdict. Comparar dos modelos.",
                       "Verdict better / worse / no clear difference with p-value and n; a warning under 20 shared cases.", "es mejor, mejora la nueva cuantización, diferencia significativa, A contra B"),
         CompareArgs, ann(True), run_compare),
    Tool("gates_correlation", _d("Do the checks of a case fail together? phi, lift, kappa, redundant gates. Correlación entre comprobaciones.",
                                 "Per pair of gates: phi, lift, kappa, P(A fails|B fails) with bootstrap 95 % intervals and a minimum-sample guard; findings in Spanish and English and which gate to drop.",
                                 "comprobaciones redundantes, fallos correlacionados, puertas, verificadores, juez redundante, kappa, phi"),
         GatesCorrelationArgs, ann(True), run_gates_correlation),
    Tool("recommend", _d("Best measured model for a task described in words, with why and runner-up. Qué modelo usar.",
                         "Guesses the category from keywords (es/en) or takes category; says so when there is not enough evidence.", "recomienda un modelo, cuál uso para, el mejor para traducir"),
         RecommendArgs, ann(True), run_recommend),
    Tool("routes_get", _d("The routing table: winner per task, what changes if published now. Tabla de rutas.", "Other Hoard apps read the published file through Hoard Link.",
                          "rutas, qué modelo usa cada app, diferencias con lo publicado"), Empty, ann(True), run_routes_get),
    Tool("routes_publish", _d("Publish the routing table to routes.json for Hoard Link. Publicar rutas.",
                              "Atomic write; categories with too few checked cases are left out; emits galton.routes.updated.", "aplicar, publicar tabla, actualizar rutas"),
         RoutesPublishArgs, ann(False, idempotent=True), run_routes_publish),
    Tool("arena_next", _d("A blind pair of answers to the same prompt to vote on. Siguiente par de la arena.", synonyms="comparar a ciegas, votar, preferencia humana"),
         ArenaNextArgs, ann(False, idempotent=False), run_arena_next),
    Tool("arena_vote", _d("Vote a|b|tie|both_bad on an arena pair. Votar en la arena.", synonyms="elegir respuesta, empate, ambas malas"), ArenaVoteArgs, ann(False, idempotent=False), run_arena_vote),
    Tool("arena_ratings", _d("Bradley-Terry ratings from the arena votes, per category. Puntuaciones de la arena.", synonyms="elo, ranking humano"),
         ArenaRatingsArgs, ann(True), run_arena_ratings),
    Tool("settings_get", _d("All settings with values, types and defaults, plus the GPU state. Ver ajustes.", synonyms="configuración, GPUs permitidas, política de rutas, juez, horas de silencio"),
         Empty, ann(True), run_settings_get),
    Tool("settings_set", _d("Change settings: allowed GPUs, llama-server path, judge, runner, watch, routes policy. Cambiar ajustes.",
                            "Allowing a GPU reserved for the owner needs confirm_reserved=true and an explicit request from the user.", "permitir GPU, ruta de llama-server, política, horas de silencio, ejecución de código"),
         SettingsSetArgs, ann(False, idempotent=True), run_settings_set),
    Tool("gpu_status", _d("Per GPU: total/used/free, allowed or reserved, leases and queue. Estado de las GPU.", synonyms="memoria de vídeo, VRAM libre, quién usa la GPU, reservas"),
         Empty, ann(True), run_gpu_status),
    Tool("notices_list", _d("Notices: regressions, improvements, new or changed models, failed runs. Avisos.", synonyms="regresión, novedades, qué ha pasado"),
         NoticesArgs, ann(False, idempotent=True), run_notices),
    Tool("housekeeping_run", _d("Tidy caches, unused images and old unvoted arena pairs; stop leftover servers. Mantenimiento.", synonyms="limpiar, ordenar"),
         Empty, ann(False, idempotent=True), run_housekeeping),
    Tool("rulebench_tasks", _d("Rule bench tasks and the exact prompts for variant A/B/C and a pressure. Tareas del banco de reglas.",
                               "Twenty small repositories (bugs, small features, refactor traps with dead code and other people's comments) with hidden tests and a reference patch.",
                               "reglas de código, prompt de sistema, variantes, alcance de cambios, presión"), RulebenchTasksArgs, ann(True), run_rulebench_tasks),
    Tool("rulebench_score", _d("Score an answer to a rule-bench task: hidden tests, lines beyond the reference, lost comments. Puntuar.",
                               "Applies the answer's file blocks in a scratch folder and runs the hidden tests (needs checks.allow_code_execution). Also reports test-first order.",
                               "evaluar cambio, líneas fuera de alcance, código muerto borrado, comentarios ajenos, test antes que código"),
         RulebenchScoreArgs, ann(False, idempotent=True), run_rulebench_score),
    Tool("harness_catalog", _d("Harnesses, variants, tasks and tools of the harness bench. Catálogo de arneses y tareas.",
                               "Four base harnesses (native_tools, json_text, xml_text, react_text), the .long and .trim variants, command-line harnesses (off by default), the 24 base tasks with their kinds "
                               "and the language bench (27 tasks in es and en, pass langs to run them).",
                               "arnés, bucle de agente, tareas con herramientas, function calling, ReAct, XML, JSON"), Empty, ann(True), run_harness_catalog),
    Tool("harness_matrix_start", _d("Run a model x harness x task matrix: model or harness at fault. Lanzar matriz de arneses.",
                                    "Same model under each harness, same token cap and turn limit in every cell. Reports pass@1, format failures apart from wrong answers, needless tool calls, turns, tokens; "
                                    "a trial whose verifier never ran is None, not 0. With langs [es, en] it runs the language-bench tasks and adds the language axis (language consistency, empty searches, calls against "
                                    "English, arguments in another language than the data). Queued on the GPU lane; use wait_s to wait, dry_run to count the trials only.",
                                    "medir arneses, mismo modelo distinto arnés, fallo de formato, function calling nativo, ReAct, evaluar agente"),
         HarnessMatrixStartArgs, ann(False, idempotent=False, open_world=True), run_harness_matrix_start, timeout_s=BRIDGE_WAIT_S),
    Tool("harness_matrix_status", _d("Progress of a harness matrix: per model state, trials done, errors. Estado de la matriz.", synonyms="cómo va la matriz de arneses, progreso"),
         HarnessMatrixRef, ann(True), run_harness_matrix_status),
    Tool("harness_matrix_result", _d("Harness matrix as a table with a short conclusion: harness vs model. Resultado de la matriz de arneses.",
                                     "Per cell: pass@1 with interval, format failure rate, wrong-answer rate, extra tool calls, turns, tokens, None count. Conclusion: whether the difference between harnesses is larger "
                                     "or smaller than between models, and the best harness per model. In a language matrix the columns are harness@lang and a language block compares each language with English.",
                                     "tabla modelo por arnés, mapa de calor, mejor arnés por modelo, qué falla, el modelo o el arnés"), HarnessMatrixRef, ann(True), run_harness_matrix_result),
    Tool("harness_cell", _d("One matrix cell: its tasks and, for one task, the traces and the reason of each failure. Detalle de una celda.",
                            "Every turn with the tool calls, results, refused calls and format errors.", "trazas, por qué falló el formato, llamadas sobrantes, depurar un arnés"),
         HarnessCellArgs, ann(True), run_harness_cell),
    Tool("harness_matrix_cancel", _d("Cancel a harness matrix: results kept, shared servers untouched. Cancelar matriz de arneses.", synonyms="parar matriz, detener"),
         HarnessMatrixRef, ann(False, idempotent=True), run_harness_matrix_cancel),
    Tool("harness_matrix_list", _d("Recent harness matrices with state and conclusion. Historial de matrices de arneses.", synonyms="matrices anteriores, mediciones de arneses"),
         HarnessMatrixListArgs, ann(True), run_harness_matrix_list),
    Tool("langbench_task", _d("Language bench: the same tool tasks in Spanish and English, side by side. Tareas del banco de idiomas.",
                              "Lists the 27 tasks (kind, domain) or, for one id, both versions: prompt, tools with their descriptions, oracle calls and final answer. canonical adds the entity map and "
                              "the type of each string: Preserve (ids, tool names, enums), Translate-Free (instructions) and Translate-Canonical (entities shared by prompts, data and checks).",
                              "tareas es en, localización, mapa canónico, tools en castellano, idioma de las herramientas"), LangbenchTaskArgs, ann(True), run_langbench_task),
    Tool("langbench_judge", _d("Judge the language of a reply, or of a tool argument against the data. Juzgar el idioma de una respuesta.",
                               "Local lexical judge: it looks only at the prose (ids, numbers, prices, brands and entity names are ignored) and returns the share of language-marked words in the expected "
                               "language; with argument=true it says whether a search argument is in the language of the data. No model is called.",
                               "consistencia de idioma, responde en otro idioma, argumento en inglés, juez local"), LangbenchJudgeArgs, ann(True), run_langbench_judge),
    Tool("videobench_catalog", _d("Video bank: briefs for animations written as code, with their author and post. Catálogo del banco de vídeo.",
                                  "Public prompts people shared for animations made with code (HTML, canvas, SVG, WebGL): those with the whole prompt published and more than 400 characters. "
                                  "Filter by category, technique or standalone (no attached file, link or image). The list is MIT; every video belongs to its author.",
                                  "prompts de animación, vídeos hechos con código, motion, explainer, 3d, qué pedir a un modelo"), VideoCatalogArgs, ann(True), run_videobench_catalog),
    Tool("videobench_prompt", _d("One video brief: the whole prompt with its author and post. Un encargo de vídeo completo.", synonyms="ver el prompt, autor, post original"),
         VideoPromptArgs, ann(True), run_videobench_prompt),
    Tool("videobench_start", _d("Video bank: a model writes animations as code, a jury scores the renders. Lanzar banco de vídeo.",
                                "Per brief: the model writes a self-contained HTML page with window.seek(t) (the HTML-animation contract of the video editor); a headless browser renders 12 frames and a "
                                "contact sheet; automatic checks say whether it renders, moves, is deterministic and stays offline; a second session scores the frames on the 7-dimension rubric "
                                "(sound is not scored: the animation is silent). The jury is a model: its scores are a judgement. Runs in the background; dry_run only shows the plan.",
                                "medir un modelo haciendo animaciones, HTML motion, jurado, rúbrica, calidad de vídeo con código"), VideoStartArgs,
         ann(False, idempotent=False, open_world=True), run_videobench_start, timeout_s=BRIDGE_WAIT_S),
    Tool("videobench_status", _d("Progress of a video-bank run: phase, briefs written, rendered and judged. Estado del banco de vídeo.", synonyms="cómo va, progreso del vídeo"),
         VideoRunRef, ann(True), run_videobench_status),
    Tool("videobench_result", _d("Video-bank run as a table: per brief, renders, moves, jury scores. Resultado del banco de vídeo.",
                                 "Summary: render rate, usable rate (renders, moves, deterministic, no page errors), mean score, per dimension and per category. Items that never reached "
                                 "the jury are None, not zero, and are left out of the means.", "tabla de resultados, notas del jurado, qué modelo hace mejores animaciones"),
         VideoRunRef, ann(True), run_videobench_result),
    Tool("videobench_item", _d("One video-bank item: the brief, automatic checks, jury scores, fixes and the files. Detalle de un encargo.",
                               "The jury's summary, critical issues and fixes; render measures (declared length, frames, errors, blocked requests); optionally the page source. "
                               "The contact sheet and frames are served by the app at /api/videobench/<run>/<brief>/sheet.png.", "ver el vídeo, hoja de contactos, fallos del jurado, el HTML"),
         VideoItemArgs, ann(True), run_videobench_item),
    Tool("videobench_cancel", _d("Cancel a video-bank run: finished items kept. Cancelar banco de vídeo.", synonyms="parar, detener"), VideoRunRef, ann(False, idempotent=True), run_videobench_cancel),
    Tool("videobench_list", _d("Recent video-bank runs with state and summary. Historial del banco de vídeo.", synonyms="ejecuciones anteriores de vídeo"), VideoListArgs, ann(True), run_videobench_list),
    Tool("briefbench_catalog", _d("Brief bench: briefs to try on several models. Catálogo de encargos.",
                                  "Page briefs (a 3D scene, an orrery, a pricing page, a dashboard, a game) are answered with one HTML document that gets rendered; text briefs are answered as written. "
                                  "Also lists the offline libraries a page may use, the command-line agents of the briefbench.cli setting, the prices set and whether a browser is available.",
                                  "mismo encargo a varios modelos, comparar modelos, catálogo de prompts, qué pedir a un modelo"), BriefCatalogArgs, ann(True), run_briefbench_catalog),
    Tool("briefbench_brief", _d("One brief of the brief bench: the whole prompt. Un encargo completo.", synonyms="ver el prompt, texto del encargo"), BriefIdArgs, ann(True), run_briefbench_brief),
    Tool("briefbench_start", _d("Same brief to several models: time, tokens, cost, grid. Mismo encargo a varios modelos.",
                                "Every model answers every brief (Sparks, Ollama, local servers, or a command-line agent as cli:<name>); a page is rendered in a headless browser and shown in a grid; "
                                "the call is timed and its tokens priced with the prices given (per million tokens). A judge model that did not write the answers scores them blind on four dimensions. "
                                "Runs in the background; dry_run only shows the plan. Read briefbench_result for the table and the grid image URL.",
                                "comparar modelos con el mismo prompt, escena 3D, arena de modelos, coste y tiempo por modelo, cuadrícula de resultados, juez"), BriefStartArgs,
         ann(False, idempotent=False, open_world=True), run_briefbench_start, timeout_s=BRIDGE_WAIT_S),
    Tool("briefbench_status", _d("Progress of a brief-bench run: phase, answers and judgements done. Estado del encargo.", synonyms="cómo va, progreso de la comparación"),
         BriefRunRef, ann(True), run_briefbench_status),
    Tool("briefbench_result", _d("Brief-bench result: time, tokens, cost and score per model, plus the grid. Resultado del encargo.",
                                 "Summary per model (mean time, tokens, tokens per second, total cost with how many answers had no price, mean score per dimension) and who is best, fastest and cheapest. "
                                 "Each brief has `grid_url`: a PNG with every model's render side by side, served by the app. Answers that never arrived are None, not zero.",
                                 "tabla de resultados, cuál es más rápido, cuál es más barato, mejor nota, cuadrícula"), BriefRunRef, ann(True), run_briefbench_result),
    Tool("briefbench_item", _d("One brief-bench answer: figures, checks, judge scores, files. Detalle de una respuesta.",
                               "The measures of that model on that brief (time, time to first token, tokens, cost), page errors, the judge's summary and problems, optionally the page source or text. "
                               "Pictures: /api/briefbench/<run>/<brief>/<slot>/shot.png.", "ver la respuesta de un modelo, el HTML, fallos del juez"), BriefItemArgs, ann(True), run_briefbench_item),
    Tool("briefbench_cancel", _d("Cancel a brief-bench run: finished answers kept. Cancelar encargo.", synonyms="parar, detener"), BriefRunRef, ann(False, idempotent=True), run_briefbench_cancel),
    Tool("briefbench_list", _d("Recent brief-bench runs with state and summary. Historial de encargos.", synonyms="comparaciones anteriores"), BriefListArgs, ann(True), run_briefbench_list),
    Tool("briefbench_delete", _d("Delete a brief-bench run and its files (needs confirm=true). Borrar encargo.", synonyms="eliminar comparación"), BriefDeleteArgs,
         ann(False, idempotent=True, destructive=True), run_briefbench_delete),
    Tool("webrebuild_catalog", _d("Website-rebuild bench: reference sites, step kinds, browser. Catálogo de reconstruir una web.",
                                  "Small local reference sites (a product page, a pricing page with a monthly/yearly switch, a to-do list, a two-page blog) with their cases: steps that act, "
                                  "checks of what the page shows and checkpoints (pictures). Also whether a Python with Playwright was found and what of WebsiteBench is in the data folder.",
                                  "reconstruir una web, clonar un sitio, benchmark de webs, WebsiteBench, fidelidad visual"), Empty, ann(True), run_webrebuild_catalog),
    Tool("webrebuild_site", _d("One reference site of the rebuild bench with its cases step by step. Una web de referencia.", synonyms="casos de prueba de la web"),
         WebSiteArgs, ann(True), run_webrebuild_site),
    Tool("webrebuild_start", _d("Models rebuild reference sites by browsing them; scored by SSIM and checks. Reconstruir una web.",
                                "Each model explores each reference in a headless browser (a text picture of every visible element: position, size, text, font, colours), writes its own "
                                "HTML/CSS/JS with tools and can preview it. Then both sites run the same cases at 1280 and 390 px: a case passes when its checks pass and every checkpoint "
                                "reaches normalized SSIM 0.99; the site's score is the share of cases passed. Time, tokens and cost per model. Runs in the background; dry_run only plans.",
                                "reconstruir web, clonar sitio, rehacer página, comparar modelos haciendo webs, WebsiteBench local, SSIM"), WebStartArgs,
         ann(False, idempotent=False, open_world=True), run_webrebuild_start, timeout_s=BRIDGE_WAIT_S),
    Tool("webrebuild_status", _d("Progress of a website-rebuild run: phase and sites built. Estado de reconstruir una web.", synonyms="cómo va la reconstrucción"),
         WebRunRef, ann(True), run_webrebuild_status),
    Tool("webrebuild_result", _d("Website-rebuild result: score, cases, SSIM, checks, time and cost per model. Resultado de reconstruir.",
                                 "Per model: mean score over sites, cases passed, mean visual score, share of checks passed, tokens, cost, build time and steps; best, fastest and cheapest. "
                                 "Per site: one row per model. Models that never built a site are None, not zero.",
                                 "tabla de reconstrucción, qué modelo rehace mejor una web, puntuación SSIM"), WebRunRef, ann(True), run_webrebuild_result),
    Tool("webrebuild_item", _d("One rebuilt site: every case, its checks and checkpoints, zones that differ. Una web reconstruida.",
                               "Each checkpoint has the reference, candidate and diff picture URLs (/api/webrebuild/<run>/<site>/<slot>/<file>), its normalized SSIM and the boxes that differ most.",
                               "qué falla en la copia, capturas, diferencias, comprobaciones fallidas"), WebItemArgs, ann(True), run_webrebuild_item),
    Tool("webrebuild_code", _d("A file a model wrote while rebuilding a site, and the list of all of them. Código reconstruido.", synonyms="ver el HTML, el CSS"),
         WebCodeArgs, ann(True), run_webrebuild_code),
    Tool("webrebuild_cancel", _d("Cancel a website-rebuild run: finished sites kept. Cancelar reconstrucción.", synonyms="parar, detener"), WebRunRef, ann(False, idempotent=True),
         run_webrebuild_cancel),
    Tool("webrebuild_list", _d("Recent website-rebuild runs with state and summary. Historial de reconstrucciones.", synonyms="ejecuciones anteriores de webs"), WebListArgs, ann(True),
         run_webrebuild_list),
    Tool("webrebuild_delete", _d("Delete a website-rebuild run and its files (needs confirm=true). Borrar reconstrucción.", synonyms="eliminar ejecución de webs"), WebDeleteArgs,
         ann(False, idempotent=True, destructive=True), run_webrebuild_delete),
    Tool("webrebuild_score", _d("Score a running site against a running reference: cases, SSIM, checks. Puntuar una copia de web.",
                                "No model: both sites go through the same cases (or one picture per route) at each width; normalized SSIM per checkpoint, checks, the share of cases "
                                "passed and the zones that differ. Cases that fail on the reference itself are left out.",
                                "comparar dos webs, fidelidad de un clon, paridad visual, SSIM entre sitios"), WebScoreArgs, ann(False, idempotent=True, open_world=True),
         run_webrebuild_score, timeout_s=BRIDGE_WAIT_S),
    Tool("webrebuild_websitebench", _d("WebsiteBench public tasks in the data folder: list, import, read one. Tareas de WebsiteBench.",
                                       "import downloads the release index, licence, notice and, per task, the instruction, the task file and the case manifest (hidden cases by kind and tier). "
                                       "A full run of those tasks goes through the agent bench (benchmark websitebench: containers and the trial runner).",
                                       "WebsiteBench, descargar tareas, 70 webs, casos ocultos"), WebsiteBenchArgs, ann(False, idempotent=True, open_world=True), run_webrebuild_websitebench),
    Tool("speechbench_engines", _d("Speech-to-text engines for the speech bench; add command engines. Motores de voz a texto.",
                                   "faster-whisper:<size> runs in a Python that has faster-whisper (found among this app and the family's venvs, or set with "
                                   "whisper_python), CPU int8 by default, one warm model per run. A command engine (name + command with {audio}, {language}) "
                                   "covers any other recogniser, e.g. a streaming model's CLI; it prints text or JSON {text, first_text_s}. Without arguments it only lists.",
                                   "motores de reconocimiento de voz, añadir motor, faster-whisper, R2T2, transcriptor, STT"),
         SpeechEngineSaveArgs, ann(False, idempotent=True), run_speechbench_engines),
    Tool("speechbench_corpus", _d("Check a speech corpus: audio files with their reference text. Comprobar un corpus de voz.",
                                  "Pairs clip.wav + clip.txt (subfolders too) or corpus.jsonl {audio, text}. Returns files, total audio, problems (no or empty "
                                  "reference) and a preview. References must be written by a person, not by a recogniser.",
                                  "corpus de audio, referencias, transcripciones de referencia, grabaciones"), SpeechCorpusArgs, ann(True), run_speechbench_corpus),
    Tool("speechbench_start", _d("Speech bench: transcribe a corpus with engines; WER, CER and latency. Lanzar banco de voz a texto.",
                                 "Every engine transcribes every file; each hypothesis is scored against its reference (corpus WER/CER = total errors over total "
                                 "reference words, with substitutions, deletions, insertions), and timed: model load, time to the first text, decode time and "
                                 "real-time factor. Runs in the background on the CPU; dry_run shows the plan.",
                                 "comparar reconocedores, tasa de error de palabras, latencia de transcripción, Whisper contra otro"),
         SpeechStartArgs, ann(False, idempotent=False), run_speechbench_start),
    Tool("speechbench_result", _d("A speech-bench run: state and per-engine WER, CER, latency, RTF. Resultado del banco de voz.",
                                  "items=true adds every file with its reference, hypothesis, WER, CER, times and errors (engine filters).",
                                  "cómo va, resultado, errores por archivo, qué motor transcribe mejor"), SpeechRunArgs, ann(True), run_speechbench_result),
    Tool("speechbench_list", _d("Recent speech-bench runs. Historial del banco de voz a texto.", synonyms="ejecuciones anteriores de voz"),
         SpeechListArgs, ann(True), lambda s, a: s.speechbench.list(a.limit)),
    Tool("speechbench_cancel", _d("Cancel a speech-bench run: files already scored are kept. Cancelar banco de voz.", synonyms="parar, detener"),
         SpeechRunArgs, ann(False, idempotent=True), lambda s, a: s.speechbench.cancel(a.run)),
    Tool("logit_judge_run", _d("Logit judge: rubric answered from next-token probabilities, base vs adapter. Juez por logits.",
                               "Instead of asking a judge to write JSON, each question (choice with labels A, B, C... or a 0-9 score) is sent with its context and the probability of every "
                               "option token is read: chosen option, distribution, expected score. Backends: a Hugging Face model in the trainer environment (with an optional LoRA "
                               "adapter: base and adapter are both scored) or an chat-completions server that returns logprobs (llama.cpp server, vLLM, Ollama). A server that "
                               "ignores logprobs is reported, never replaced by a generated answer. Stored as a run; compare sets by their deltas.",
                               "juez logit, probabilidades del siguiente token, logprobs, rúbrica, antes y después del adaptador, LoRA contra base, puntuación esperada"),
         LogitRunArgs, ann(False, idempotent=False, open_world=True), run_logit_judge_run, timeout_s=BRIDGE_WAIT_S),
    Tool("logit_judge_result", _d("A logit-judge run: totals, distributions and base-vs-adapter deltas. Resultado del juez logit.",
                                  synonyms="ver el juez logit, deltas, antes y después, distribución de probabilidad"), LogitResultArgs, ann(True), run_logit_judge_result),
    Tool("logit_judge_list", _d("Recent logit-judge runs. Historial del juez por logits.", synonyms="ejecuciones anteriores del juez logit"), LogitListArgs, ann(True), run_logit_judge_list),
    Tool("logit_judge_probe", _d("Check whether a server returns logprobs. Servidor con logprobs.",
                                 "Asks one two-option question and reports whether the server sent the alternatives of the first token, unreachable, or ignored the request.",
                                 "comprobar logprobs, llama-server, vLLM, Ollama, top_logprobs"), LogitProbeArgs, ann(True, open_world=True), run_logit_judge_probe),
    Tool("logit_judge_cancel", _d("Stop a running logit-judge run (kills the model worker). Cancelar el juez por logits.", synonyms="parar, detener"),
         LogitCancelArgs, ann(False, idempotent=True), run_logit_judge_cancel),
    Tool("logit_judge_delete", _d("Delete a logit-judge run for good (confirm=true). Borrar una ejecución del juez por logits.",
                                  "Removes the run and its stored distributions from the history, runs_list and comparisons; a run still working is refused (cancel it first). "
                                  "run_discard only hides a suite run's results from the statistics; this removes a logit-judge run entirely.",
                                  "borrar, eliminar, quitar ejecución del juez logit"),
         LogitDeleteArgs, ann(False, destructive=True), run_logit_judge_delete),
    Tool("verdict_compare", _d("Measure yes/no predictors against known answers, with intervals. Comparar predictores de sí o no.",
                               "Validation cases choose each system's calibration and threshold; test cases are measured once: ranking (area under the ROC curve), average precision, "
                               "accuracy, precision, recall, share of alerts, calibration, figures per label, and the paired difference with the baseline. Intervals resample whole groups.",
                               "clasificador, acierto, precisión y cobertura, calibración, curva ROC, umbral, falsos avisos, comparar con la base"),
         VerdictCompareArgs, ann(False, idempotent=False), run_verdict_compare),
    Tool("verdict_result", _d("One comparison of yes/no predictors in full. Resultado de una comparación de predictores.",
                              synonyms="ver acierto, intervalos, calibración, por repositorio"), VerdictResultArgs, ann(True), run_verdict_result),
    Tool("verdict_list", _d("Recent comparisons of yes/no predictors. Historial de comparaciones de predictores.", synonyms="ejecuciones anteriores, clasificadores medidos"),
         VerdictListArgs, ann(True), run_verdict_list),
    Tool("verdict_delete", _d("Delete a comparison of yes/no predictors (confirm=true). Borrar una comparación de predictores.", synonyms="eliminar, quitar del historial"),
         VerdictDeleteArgs, ann(False, destructive=True), run_verdict_delete),
    Tool("agentbench_catalog", _d("Agent bench: benchmarks, their task subsets and the configured agent harnesses. Catálogo del banco de agentes.",
                                  "Published agentic benchmarks (terminal work, repository fixes, multi-language edits, dialogues with tools, algorithmic problems), the fixed "
                                  "subset Galton uses of each with its dev and test split, and the harness lines of the setting agentbench.harnesses.",
                                  "benchmarks de agentes, arneses reales, terminal, swe, polyglot, tau, livecodebench"), Empty, ann(True), run_agentbench_catalog),
    Tool("agentbench_start", _d("Run real agent harnesses on published benchmarks with one model. Lanzar campaña de agentes.",
                                "Each task runs in its own container: the harness is installed, works on the task, then the task's hidden tests decide. Same tasks, same model, "
                                "same limits for every harness. Trials whose verifier never ran are None, not 0, and are retried. Runs in the background; dry_run shows the subsets.",
                                "comparar arneses, qué agente es mejor con este modelo, campaña, benchmark de agentes"),
         AgentBenchStartArgs, ann(False, idempotent=False, open_world=True), run_agentbench_start),
    Tool("agentbench_status", _d("Progress of an agent-bench campaign. Estado de la campaña de agentes.", synonyms="cómo va la campaña, progreso del banco de agentes"),
         AgentBenchRef, ann(True), run_agentbench_status),
    Tool("agentbench_result", _d("Agent-bench board: pass rate per benchmark and harness, with ranking. Resultado de la campaña.",
                                 "Per cell: verified trials, pass rate with its 95 % interval, None trials apart, failure reasons, tokens, time. Per benchmark: ranking, the focus "
                                 "harness's paired wins and losses against each other harness with an exact sign test.",
                                 "clasificación de arneses, quién gana, mapa de calor, comparación por tarea"), AgentBenchResultArgs, ann(True), run_agentbench_result),
    Tool("agentbench_cell", _d("One cell of a campaign: every trial of a harness on a benchmark. Detalle de una celda.", synonyms="qué tareas falló, por qué falló"),
         AgentBenchCellArgs, ann(True), run_agentbench_cell),
    Tool("agentbench_trial", _d("One trial with the logs the harness and the verifier left. Detalle de una prueba con sus registros.",
                                synonyms="log del agente, salida de los tests, depurar arnés"), AgentBenchTrialArgs, ann(True), run_agentbench_trial),
    Tool("agentbench_sync", _d("Read a campaign's job folders again into the database. Releer las carpetas de la campaña.", synonyms="actualizar resultados"),
         AgentBenchRef, ann(False, idempotent=True), run_agentbench_sync),
    Tool("agentbench_cancel", _d("Cancel an agent-bench campaign: trials already finished are kept. Cancelar campaña de agentes.", synonyms="parar campaña"),
         AgentBenchRef, ann(False, idempotent=True), run_agentbench_cancel),
    Tool("agentbench_list", _d("Recent agent-bench campaigns. Historial de campañas de agentes.", synonyms="campañas anteriores"),
         AgentBenchListArgs, ann(True), run_agentbench_list),
    Tool("tournament_table", _d("Tournament of agent harnesses: every harness, every duel and the standings. Tabla del torneo de arneses.",
                                "Read from the job folders of the agent bench with the duels of the setting tournament.duels. Solved tasks, time and tokens per benchmark, won, "
                                "tied and lost benchmarks, tasks only one side solved, sign test, builds, repeated trials, and the method in plain sentences. Never starts anything.",
                                "quién va ganando, torneo, duelos, marcador, eliminados, resultados de todos los arneses"), TournamentTableArgs, ann(True), run_tournament_table),
    Tool("tournament_duel", _d("One duel task by task: who solved it, time, tokens and trial folders. Detalle de un duelo.",
                               synonyms="qué tareas pierde, qué tarea gana el rival, carpetas de los ensayos"), TournamentDuelArgs, ann(True), run_tournament_duel),
    Tool("tournament_export", _d("Write the shareable tournament report: HTML page, PNG picture, Markdown, CSV or JSON. Exportar el torneo.",
                                 "The page is self-contained (no scripts, nothing from the network). It prints what the focus harness loses as plainly as what it wins, and how it was measured.",
                                 "compartir resultados, informe del torneo, imagen para publicar, tabla compartible"),
         TournamentExportArgs, ann(False, idempotent=True), lambda s, a: s.tournament.export(a.format, lang=a.lang, folder=a.folder), timeout_s=150.0),
    Tool("tournament_note", _d("Add or change an incident note of the tournament report. Anotar una incidencia del torneo.",
                               "For what the numbers alone do not say: a launcher that failed, a trial that read the evaluator's solution. With tasks and exclude the report also shows "
                               "the score without them, next to the official one.", "incidencia, aclaración, análisis de sensibilidad, par contaminado"),
         TournamentNoteArgs, ann(False, idempotent=False), lambda s, a: s.tournament.note_save(**a.model_dump())),
    Tool("tournament_note_remove", _d("Delete an incident note of the tournament (confirm=true). Borrar una nota del torneo.", synonyms="quitar nota"),
         TournamentNoteRemoveArgs, ann(False, destructive=True), run_tournament_note_remove),
    Tool("pygmalion_suit_eval_define", _d("Define a suit evaluation: cases with executable checks and a candidate. Definir evaluación de traje.",
                                          "Three arms are compared: generic tools, the current suit and a candidate improvement. Cases the candidate was built from "
                                          "(used_for_building, candidate.built_from_cases) are excluded from the score.",
                                          "evaluar un traje, casos de aceptación, brazos, mejora candidata, comprobaciones ejecutables"),
         SuitEvalDefineArgs, ann(False, idempotent=True), run_suit_eval_define),
    Tool("pygmalion_suit_library", _d("Suit library: Darwin's suits with their evaluations and decision. Biblioteca de trajes.",
                                      "One suit per kind of engagement, read from Darwin's Hoard (suiteval.darwin_url); each with the evaluations kept here and "
                                      "the decision of the latest: adopt, keep, tradeoff or insufficient. Without Darwin, the suits known from local evaluations.",
                                      synonyms="biblioteca de trajes, qué encargos sabes resolver, trajes por tipo de encargo, adoptar mejora"),
         SuitLibraryArgs, ann(True, open_world=True), lambda s, a: s.suiteval.library()),
    Tool("pygmalion_suit_eval_list", _d("List suit evaluations with cases, scored cases and export state. Evaluaciones de trajes.", synonyms="evaluaciones de un traje, historial"),
         SuitEvalListArgs, ann(True), lambda s, a: s.suiteval.list(a.suit)),
    Tool("pygmalion_suit_eval_get", _d("One suit evaluation: definition, records and score per arm with warnings. Detalle de una evaluación.",
                                       synonyms="ver evaluación de traje, resultados por caso"), SuitEvalRef, ann(True), lambda s, a: s.suiteval.get(a.id)),
    Tool("pygmalion_suit_eval_record", _d("Record what an arm produced for a case; checks run on it. Registrar resultado de un caso.",
                                          "Runs the case's checks on the deliverable folder, answer text, numbers and judge verdicts given. Calling again for the same "
                                          "case, arm and run updates it, so a person can add correction_minutes later.",
                                          "registrar un caso, minutos de corrección, tiempo total, defectos, tokens"),
         SuitEvalRecordArgs, ann(False, idempotent=True), lambda s, a: s.suiteval.record(eval=a.id, **a.model_dump(exclude={"id"}))),
    Tool("pygmalion_suit_eval_check", _d("Try acceptance checks on a folder or text without saving. Probar comprobaciones.",
                                         synonyms="probar un criterio de aceptación, esquema JSON, tolerancia numérica, expresión regular"),
         SuitEvalCheckArgs, ann(True), lambda s, a: s.suiteval.check(**a.model_dump())),
    Tool("pygmalion_suit_eval_score", _d("Score a suit evaluation per arm, with spread; build cases excluded. Puntuar evaluación.",
                                         "check_changes lists lost and gained checks by case and matching run number against current, with pending and unmatched counts. Cases used to build the candidate are excluded. "
                                         "verdict answers candidate_vs_current and current_vs_generic with adopt, keep, tradeoff or insufficient: accepted "
                                         "deliverables first, then correction minutes, defects and time; tokens are reported but never decide.",
                                         "agregado por brazo, dispersión, candidato frente a actual, casos excluidos"), SuitEvalRef, ann(True), lambda s, a: s.suiteval.score(a.id)),
    Tool("pygmalion_suit_eval_export", _d("Send a suit evaluation to Darwin's Hoard or write a JSON file. Exportar a Darwin.",
                                          "Refused while no case outside the building set has a result. In Darwin the suit becomes evaluated.",
                                          "enviar resultados a Darwin, marcar traje como evaluado, fichero de importación"),
         SuitEvalExportArgs, ann(False, idempotent=True, open_world=True), lambda s, a: s.suiteval.export(a.id, mode=a.mode, url=a.url)),
    Tool("pygmalion_suit_eval_delete", _d("Delete a suit evaluation and its results (confirm=true). Borrar evaluación de traje.", synonyms="quitar evaluación"),
         SuitEvalDeleteArgs, ann(False, destructive=True), run_suit_eval_delete),
    Tool("rag_sets", _d("RAG bench: case sets with their documents, cases by state and runs. Conjuntos de casos RAG.",
                        "A case set is a small corpus plus cases: a question, the passages that answer it and the expected answer. Start here to evaluate a RAG pipeline "
                        "piece by piece (retriever, reranker, generator).",
                        "evaluar un RAG, tubería RAG, recuperador, reordenador, generador, conjuntos de preguntas"), Empty, ann(True), lambda s, a: cap_result(s.ragbench.sets())),
    Tool("rag_set_save", _d("Create a RAG case set from documents, or add documents and cases to one. Crear conjunto de casos RAG.",
                            "Documents come as texts or as absolute paths of text files and folders. Cases can be written by hand here, or proposed by a model with "
                            "rag_cases_generate.", "corpus de prueba, documentos, añadir casos, conjunto de evaluación RAG"),
         RagSetSaveArgs, ann(False, idempotent=False), run_rag_set_save),
    Tool("rag_set_get", _d("One RAG case set: documents, cases with their passages and its runs. Detalle de un conjunto RAG.", synonyms="ver casos, casos propuestos, pasajes de referencia"),
         RagSetGetArgs, ann(True), lambda s, a: cap_result(s.ragbench.set_get(a.set, status=a.status, with_text=a.with_text))),
    Tool("rag_set_delete", _d("Delete a RAG case set with its cases and runs (confirm=true). Borrar conjunto de casos RAG.", synonyms="quitar conjunto, borrar corpus de prueba"),
         RagSetDeleteArgs, ann(False, destructive=True), run_rag_set_delete),
    Tool("rag_cases_generate", _d("A model proposes RAG cases from the set's documents, for a person to review. Generar casos RAG.",
                                  "For fragments spread over the documents the model writes a question, the short answer and the sentence that supports it; the quote is "
                                  "checked against the fragment and becomes the reference passage. Cases stay proposed until accepted (rag_cases_review).",
                                  "generar preguntas del corpus, casos sintéticos, no escribir el conjunto a mano, preguntas con su pasaje de origen"),
         RagCasesGenerateArgs, ann(False, idempotent=False, open_world=True), lambda s, a: cap_result(s.ragbench.cases_generate(**a.model_dump())), timeout_s=BRIDGE_WAIT_S),
    Tool("rag_case_save", _d("Add a RAG case by hand or edit one: question, passages, expected answer, state. Guardar caso RAG.",
                             "With id, only the fields given change; status accepts or rejects it.", "editar caso, corregir pregunta, aceptar caso, pregunta sin respuesta"),
         RagCaseSaveArgs, ann(False, idempotent=True), lambda s, a: s.ragbench.case_save(**a.model_dump())),
    Tool("rag_cases_review", _d("Accept or reject proposed RAG cases, some or all. Revisar casos RAG propuestos.", synonyms="aceptar todos, rechazar casos, revisión de casos generados"),
         RagCasesReviewArgs, ann(False, idempotent=True), lambda s, a: s.ragbench.cases_review(**a.model_dump())),
    Tool("rag_case_remove", _d("Delete one RAG case (confirm=true). Borrar un caso RAG.", synonyms="quitar caso"), RagCaseRemoveArgs, ann(False, destructive=True), run_rag_case_remove),
    Tool("rag_probe", _d("Ask a RAG pipeline one question and see its passages and answer; nothing stored. Probar tubería RAG.",
                         "To check an adapter (faustus, http) or a configuration before a run: what was retrieved, the order after the reranker, what the generator got and what "
                         "it answered.", "probar adaptador, ver qué recupera, depurar tubería, una pregunta de prueba"),
         RagProbeArgs, ann(True, open_world=True), lambda s, a: cap_result(s.ragbench.probe(pipeline=a.pipeline, question=a.question, set=a.set)), timeout_s=BRIDGE_WAIT_S),
    Tool("rag_run_start", _d("Evaluate a RAG pipeline on a case set, piece by piece. Evaluar una tubería RAG.",
                             "Every accepted case is asked; per piece it measures retrieval (recall@k, MRR, nDCG), reranking (the same before and after) and generation "
                             "(faithfulness to the passages, coverage of the expected answer, abstention), and attributes each failure to the piece that caused it. Runs in "
                             "the background: follow it with rag_run_status and read rag_run_result.",
                             "qué pieza falla, evaluar RAG de Faustus, evaluar por HTTP, recall, fidelidad, alucinación, atribución de fallos"),
         RagRunStartArgs, ann(False, idempotent=False, open_world=True), run_rag_run_start, timeout_s=BRIDGE_WAIT_S),
    Tool("rag_run_status", _d("Progress of a RAG pipeline run. Estado de una evaluación RAG.", synonyms="cómo va, progreso de la evaluación RAG"),
         RagRunRef, ann(True), lambda s, a: s.ragbench.status(a.run)),
    Tool("rag_run_result", _d("A RAG run by piece: retrieval, reranking, generation and what each failure is due to. Resultado RAG.",
                              "summary.attribution says how many failures belong to the retriever (the passage never arrived), to the ranking (it arrived but was left "
                              "outside the cut) and to the generator (it had the passage and abstained, invented or answered something else), with the share of each. "
                              "With case, the whole trace of one case.",
                              "el N % de los fallos son del recuperador, por qué falla, traza de un caso, pasajes recuperados"),
         RagRunResultArgs, ann(True), lambda s, a: cap_result(s.ragbench.result(a.run, case=a.case, only_failed=a.only_failed))),
    Tool("rag_run_list", _d("Recent RAG pipeline runs with pass rate and main failing piece. Historial de evaluaciones RAG.", synonyms="evaluaciones RAG anteriores"),
         RagRunListArgs, ann(True), lambda s, a: cap_result(s.ragbench.list(set=a.set, limit=a.limit))),
    Tool("rag_run_cancel", _d("Cancel a RAG pipeline run: finished cases are kept. Cancelar evaluación RAG.", synonyms="parar evaluación RAG"),
         RagRunRef, ann(False, idempotent=True), lambda s, a: s.ragbench.cancel(a.run)),
    Tool("rag_run_delete", _d("Delete a RAG pipeline run and its results (confirm=true). Borrar evaluación RAG.", synonyms="quitar ejecución RAG"),
         RagRunDeleteArgs, ann(False, destructive=True), run_rag_run_delete),
    Tool("rag_compare", _d("Compare two RAG runs case by case: fixed, broken, and in which piece. Comparar dos tuberías RAG.",
                           "For two configurations over the same case set (two fragment sizes, with and without reranker, two models): cases improved and regressed with an "
                           "exact sign test, the change of every piece's measures, where the failures moved, and what differs between the two pipelines.",
                           "comparar configuraciones, tamaño de fragmento, con y sin reordenador, antes y después"),
         RagCompareArgs, ann(True), lambda s, a: cap_result(s.ragbench.compare(a.a, a.b))),
    Tool("evaluate_procedure_pair", _d("Evaluate two procedures on the same cases for Dorian. Evaluar dos procedimientos.",
                                       "Dorian's family contract: procedures A and B, cases (input and expected file) and success checks, all "
                                       "as Atlas file references. Each procedure is applied to each input with the local model; the JSON "
                                       "answer is checked (field as JSON pointer or dotted path; eq, contains, gte) or, without checks, compared "
                                       "with the expected file. A JSON report is filed in the request's Atlas project. Answers pending at once; "
                                       "the same request_id always gives the same receipt (read it with family_delivery_get).",
                                       "comparar procedimientos, casos de prueba, A/B, criterio de éxito, Dorian"),
         procedure_pairs.ProcedureRequest, ann(False, idempotent=True),
         lambda s, a: procedure_pairs.for_services(s).receive(a)),
    Tool("family_delivery_get", _d("Read the receipt of a procedure evaluation by its request id. Recibo de una evaluación.",
                                   "pending, done (with the report and each case's result for A and B) or failed (with a code and whether "
                                   "a retry may help); missing for an id never received.", "estado del envío, recibo, Dorian"),
         procedure_pairs.DeliveryQuery, ann(True), lambda s, a: procedure_pairs.for_services(s).delivery_get(a.request_id)),
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
assert len(TOOLS_BY_NAME) == len(TOOLS)


def tool_catalog() -> list[dict]:
    return _catalog(TOOLS)


def call_tool(services: Services, name: str, arguments: dict | None, caller: str = "") -> Any:
    """Run a tool by name. Raises ``KeyError`` (the shared ``UnknownTool``) for an unknown name and pydantic's ``ValidationError`` for bad arguments."""
    with caller_name(caller) if caller else contextlib.nullcontext():
        return _call_tool(TOOLS, services, name, arguments)


__all__ = ["TOOLS", "TOOLS_BY_NAME", "AGENT_INSTRUCTIONS", "call_tool", "tool_catalog", "uncapped", "cap_result", "MAX_RESULT_BYTES"]
