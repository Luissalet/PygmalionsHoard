"""Procedure evaluations that Dorian asks for (``evaluate_procedure_pair``).

Dorian sends two procedures (A and B), test cases (input and expected file) and success checks, all as Atlas file
references. Pygmalion applies each procedure to each case input with the local model (through the hub), checks the
JSON answer, files a JSON report in the Atlas project of the request and answers with a receipt that points to that
exact report revision, with each case's result for A and B. The same request id always gives the same receipt.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Literal, Optional, Union
import urllib.error
from urllib.parse import urlsplit
import urllib.request

from pydantic import BaseModel, ConfigDict, Field

from .hoard_link import fam_open, family, where

OPERATION = "evaluate_procedure_pair"
MAX_TEXT = 12000
APPLY = ("Apply the procedure above to the input the user sends. Follow the procedure exactly. Answer only with one "
         "JSON object with the fields the procedure asks for; no text around it.")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ref(_Strict):
    uri: str = Field(min_length=1, max_length=2000)
    revision: str = Field(max_length=300)
    locator: Optional[str] = Field(None, max_length=500)


class Pair(_Strict):
    left: Ref
    right: Ref


class Case(_Strict):
    key: str = Field(min_length=1, max_length=200)
    input: Ref
    expected: Ref


class Check(_Strict):
    key: str = Field(min_length=1, max_length=200)
    field: str = Field(max_length=500)
    op: Literal["eq", "contains", "gte"]
    expected: Union[str, int, float, bool, None] = None


class ProcedurePayload(_Strict):
    cases: list[Case] = Field(min_length=1, max_length=50)
    variants: Pair
    success: list[Check] = Field(default_factory=list, max_length=50)


class ProcedureRequest(_Strict):
    v: Literal[1]
    request_id: str = Field(min_length=1, max_length=200, description="Dorian's request id; the same id gives the same receipt.")
    flow_id: str = Field(min_length=1, max_length=200)
    origin: Ref
    scope: dict[str, str]
    project: Ref
    payload: ProcedurePayload


class DeliveryQuery(_Strict):
    request_id: str = Field(min_length=1, max_length=200, description="Request id of an evaluation sent to this app.")


class Unavailable(Exception):
    def __init__(self, code: str, retryable: bool = True):
        super().__init__(code)
        self.code, self.retryable = code, retryable


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def failure(request_id: str, code: str, retryable: bool = False) -> dict:
    return {"status": "failed", "request_id": request_id, "code": code, "retryable": retryable}


_MISSING = object()


def lookup(value: Any, field: str) -> Any:
    """``/a/0/b`` is a JSON pointer; ``a.b`` a dotted path; an empty field is the whole answer."""
    parts = [p.replace("~1", "/").replace("~0", "~") for p in field[1:].split("/")] if field.startswith("/") else \
        [p for p in field.split(".") if p]
    for part in parts:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return _MISSING
    return value


def check_passes(output: Any, check: dict) -> bool:
    value, expected = lookup(output, check["field"]), check["expected"]
    if check["op"] == "eq":
        return (value is _MISSING or value is None) if expected is None else value == expected
    if value is _MISSING:
        return False
    if check["op"] == "contains":
        if isinstance(value, str):
            return str(expected) in value
        return isinstance(value, (list, dict)) and expected in value
    number = (int, float)
    return (isinstance(value, number) and not isinstance(value, bool) and isinstance(expected, number)
            and not isinstance(expected, bool) and value >= expected)


def matches_expected(output: Any, expected_text: str) -> bool:
    """Without checks a case passes when the answer agrees with the expected file: every field of an expected JSON
    object, or the same text."""
    try:
        expected = json.loads(expected_text)
    except ValueError:
        expected = None
    if isinstance(expected, dict):
        return isinstance(output, dict) and all(output.get(k) == v for k, v in expected.items())
    answer = output.get("text") if isinstance(output, dict) and set(output) == {"text"} else output
    return (answer if isinstance(answer, str) else canonical(answer)).strip() == expected_text.strip()


def atlas_text(call: Callable, ref: dict) -> str:
    address = fam_open.parse(ref["uri"])
    if not address or (address["app"], address["kind"]) != ("atlas", "file") or not address["id"]:
        raise Unavailable("comparison_input_unsupported", retryable=False)
    answer = call("atlas", "atlas_file_preview", {"file_id": address["id"], "revision": ref["revision"]}, timeout=15)
    result = answer.get("result") if isinstance(answer, dict) else None
    if not isinstance(answer, dict) or not answer.get("ok") or not isinstance(result, dict):
        raise Unavailable("atlas_unavailable")
    if result.get("state") not in ("ready", "partial") or not isinstance(result.get("text"), str):
        raise Unavailable("comparison_input_missing", retryable=False)
    return result["text"][:MAX_TEXT]


DORIAN_URL = "http://127.0.0.1:8741"
ROUTED = ("atlas_file_preview", "atlas_file_upload")


def dorian_route(request_id: str, tool: str, arguments: dict, timeout: float = 20.0) -> dict:
    """Dorian's family route for the requests it sent (``POST /family/comparisons/call``, loopback): the request's
    Atlas files are read and the report is filed in its project through Dorian, so Pygmalion needs no Atlas
    membership. Same answer shape as a family call (``{ok, result}``)."""
    root = (os.environ.get("PYGMALION_DORIAN_URL") or where.app_url("dorian", DORIAN_URL) or DORIAN_URL).rstrip("/")
    if (urlsplit(root).hostname or "") not in ("127.0.0.1", "localhost", "::1"):
        return {"ok": False, "error": "dorian_not_local"}
    request = urllib.request.Request(
        root + "/family/comparisons/call", method="POST",
        data=json.dumps({"request_id": request_id, "tool": tool, "arguments": arguments}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Hoard-App": "pygmalion"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as error:
        return {"ok": False, "status": error.code, "error": "dorian_refused"}
    except (OSError, ValueError):
        return {"ok": False, "error": "dorian_unavailable"}
    return body if isinstance(body, dict) else {"ok": False, "error": "dorian_unavailable"}


def atlas_upload(call: Callable, project_id: str, name: str, data: bytes, upload_id: str) -> dict:
    answer = call("atlas", "atlas_file_upload", {
        "project_id": project_id, "upload_id": upload_id, "name": name, "size": len(data), "offset": 0,
        "data": base64.b64encode(data).decode("ascii"),
    }, timeout=20)
    result = answer.get("result") if isinstance(answer, dict) else None
    file = result.get("file") if isinstance(result, dict) else None
    if not isinstance(answer, dict) or not answer.get("ok") or not isinstance(file, dict) or not file.get("id"):
        error = str(answer.get("error") or "") if isinstance(answer, dict) else ""
        raise Unavailable("atlas_project_access" if "member" in error else "atlas_unavailable")
    revision = file.get("revision") or "sha256:" + sha256(data).hexdigest()
    if revision != "sha256:" + sha256(data).hexdigest():
        raise Unavailable("atlas_revision_changed")
    return {"uri": file.get("uri") or f"hoard://atlas/file/{file['id']}", "revision": revision}


class ProcedurePairs:
    """Receipts by request id in ``procedure-pairs.sqlite3``; the evaluation runs in a background thread and a pending
    receipt left by a restart is picked up again by the next ``family_delivery_get``."""

    def __init__(self, data_dir: Path, *, call: Optional[Callable] = None, chat: Optional[Callable] = None,
                 route: Optional[Callable] = None, background: bool = True):
        self.path = Path(data_dir) / "procedure-pairs.sqlite3"
        self.call = call or family.call
        self.route = route or dorian_route
        self.chat = chat or family.chat
        self.background = background
        self._running: set[str] = set()
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS deliveries(request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                          envelope TEXT NOT NULL, receipt TEXT NOT NULL, updated_at TEXT NOT NULL)""")

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _row(self, request_id: str):
        with self._db() as db:
            return db.execute("SELECT * FROM deliveries WHERE request_id=?", (request_id,)).fetchone()

    def _save(self, request_id: str, receipt: dict) -> dict:
        with self._db() as db:
            db.execute("UPDATE deliveries SET receipt=?, updated_at=? WHERE request_id=?",
                       (canonical(receipt), datetime.now(timezone.utc).isoformat(), request_id))
        return receipt

    def receive(self, request: ProcedureRequest) -> dict:
        envelope = request.model_dump(exclude_none=True)
        for check, values in zip(request.payload.success, envelope["payload"]["success"]):
            values["expected"] = check.expected          # a None expected value is part of the check
        project = fam_open.parse(request.project.uri)
        if not project or (project["app"], project["kind"]) != ("atlas", "project") or not project["id"]:
            return failure(request.request_id, "atlas_project_missing")
        fingerprint = sha256(canonical(envelope).encode()).hexdigest()
        pending = {"status": "pending", "request_id": request.request_id}
        with self._db() as db:
            db.execute("""INSERT OR IGNORE INTO deliveries(request_id, fingerprint, envelope, receipt, updated_at)
                          VALUES (?, ?, ?, ?, ?)""", (request.request_id, fingerprint, canonical(envelope),
                                                      canonical(pending), datetime.now(timezone.utc).isoformat()))
        row = self._row(request.request_id)
        if row["fingerprint"] != fingerprint:
            return failure(request.request_id, "request_mismatch")
        receipt = json.loads(row["receipt"])
        if receipt["status"] == "failed" and receipt.get("retryable"):
            receipt = self._save(request.request_id, pending)
        return self._resume(request.request_id, receipt)

    def delivery_get(self, request_id: str) -> dict:
        row = self._row(request_id)
        if row is None:
            return {"status": "missing", "request_id": request_id}
        return self._resume(request_id, json.loads(row["receipt"]))

    def _resume(self, request_id: str, receipt: dict) -> dict:
        if receipt["status"] != "pending":
            return receipt
        with self._lock:
            if request_id in self._running:
                return receipt
            self._running.add(request_id)
        if not self.background:
            return self._work(request_id)
        threading.Thread(target=self._work, args=(request_id,), name="pygmalion-procedure-pair", daemon=True).start()
        return receipt

    def _work(self, request_id: str) -> dict:
        try:
            envelope = json.loads(self._row(request_id)["envelope"])
            try:
                receipt = self._evaluate(envelope)
            except Unavailable as error:
                receipt = failure(request_id, error.code, error.retryable)
            except Exception:  # noqa: BLE001 - a receipt always ends the request
                receipt = failure(request_id, "evaluation_failed", True)
            return self._save(request_id, receipt)
        finally:
            with self._lock:
                self._running.discard(request_id)

    def _apply(self, procedure: str, case_input: str) -> Any:
        answer = self.chat([{"role": "system", "content": procedure + "\n\n" + APPLY},
                            {"role": "user", "content": case_input}], json=True, max_tokens=1500, timeout=180.0)
        if not isinstance(answer, dict) or not answer.get("ok"):
            raise Unavailable("model_unavailable")
        parsed = answer.get("json")
        return parsed if isinstance(parsed, (dict, list)) else {"text": answer.get("text") or ""}

    def _call(self, envelope: dict) -> Callable:
        """Atlas through Dorian for the requests Dorian sent (no Atlas membership needed), else directly."""
        origin = fam_open.parse(envelope["origin"]["uri"]) or {}
        if origin.get("app") != "dorian":
            return self.call
        request_id = envelope["request_id"]

        def routed(app: str, tool: str, arguments: dict, timeout: float = 20.0) -> dict:
            if app == "atlas" and tool in ROUTED:
                return self.route(request_id, tool, arguments, timeout)
            return self.call(app, tool, arguments, timeout=timeout)
        return routed

    def _evaluate(self, envelope: dict) -> dict:
        payload, request_id = envelope["payload"], envelope["request_id"]
        project = fam_open.parse(envelope["project"]["uri"])
        texts: dict[str, str] = {}
        call = self._call(envelope)

        def text(ref: dict) -> str:
            key = canonical(ref)
            if key not in texts:
                texts[key] = atlas_text(call, ref)
            return texts[key]

        procedures = {side: text(ref) for side, ref in payload["variants"].items()}
        cases = []
        for case in payload["cases"]:
            case_input, expected = text(case["input"]), text(case["expected"])
            row: dict[str, Any] = {"key": case["key"], "input": case["input"], "expected": case["expected"]}
            for side in ("left", "right"):
                output = self._apply(procedures[side], case_input)
                failed = [check["key"] for check in payload["success"] if not check_passes(output, check)]
                passed = not failed if payload["success"] else matches_expected(output, expected)
                row[side] = {"pass": passed, "failed_checks": failed, "output": output}
            cases.append(row)
        report = {
            "v": 1, "kind": "procedure_evaluation", "evaluator": "pygmalion", "request_id": request_id,
            "flow_id": envelope["flow_id"], "origin": envelope["origin"], "project": envelope["project"],
            "variants": payload["variants"], "success": payload["success"], "cases": cases,
        }
        data = json.dumps(report, ensure_ascii=True, sort_keys=True, indent=1).encode("ascii")
        digest = sha256(data).hexdigest()
        ref = atlas_upload(call, project["id"], f"pygmalion-procedure-evaluation-{digest[:12]}.json", data,
                           sha256(f"pygmalion:{OPERATION}:{request_id}:{digest}".encode()).hexdigest())
        results = [{
            "key": row["key"],
            **{f"{side}_pass": row[side]["pass"] for side in ("left", "right")},
            **{f"{side}_output": {**ref, "locator": f"case:{row['key']}/{side}"} for side in ("left", "right")},
            **{f"{side}_failed_checks": row[side]["failed_checks"] for side in ("left", "right")},
        } for row in cases]
        return {
            "status": "done", "request_id": request_id, "result": ref, "outputs": [ref],
            "details": {"cases": results,
                        "left_passes": sum(r["left_pass"] for r in results),
                        "right_passes": sum(r["right_pass"] for r in results)},
        }


def for_services(svc: Any) -> ProcedurePairs:
    """One store per running studio, next to its other data."""
    pairs = getattr(svc, "_procedure_pairs", None)
    if pairs is None:
        pairs = svc._procedure_pairs = ProcedurePairs(svc.config.data_dir)
    return pairs
