"""Dorian's procedure evaluation contract, with a fake hub (Atlas and the model) and synthetic files."""

import base64
from hashlib import sha256
import json
from types import SimpleNamespace

from galton_hoard.agent_tools import call_tool
from galton_hoard.procedure_pairs import ProcedurePairs, check_passes, matches_expected

FILES = {
    "proc-a": "Return {\"status\": \"ready\", \"total\": the sum}.",
    "proc-b": "Return {\"status\": \"draft\"}.",
    "in-1": "2 + 3", "exp-1": "{\"total\": 5}",
}


def ref(name):
    return {"uri": f"hoard://atlas/file/{name}", "revision": "sha256:" + sha256(name.encode()).hexdigest()}


def envelope(request_id="synthetic-eval-1", success=None):
    return {
        "v": 1, "request_id": request_id, "flow_id": request_id,
        "origin": {"uri": "hoard://dorian/card/synthetic-card", "revision": "r1"},
        "scope": {"sphere": "personal", "project": "synthetic-project"},
        "project": {"uri": "hoard://atlas/project/synthetic-project", "revision": "p1"},
        "payload": {
            "variants": {"left": ref("proc-a"), "right": ref("proc-b")},
            "cases": [{"key": "sum", "input": ref("in-1"), "expected": ref("exp-1")}],
            "success": success if success is not None else [
                {"key": "ready", "field": "/status", "op": "eq", "expected": "ready"},
                {"key": "error", "field": "error", "op": "eq", "expected": None},
            ],
        },
    }


def studio(tmp_path):
    """Dorian sent the request, so Atlas is reached through Dorian's family route: no Atlas membership needed."""
    uploads, prompts, routed = {}, [], []

    def call(app, tool, args, **_):
        raise AssertionError("a request Dorian sent never reaches Atlas directly")

    def route(request_id, tool, args, timeout=0):
        routed.append((request_id, tool))
        if tool == "atlas_file_preview":
            assert args["revision"] == ref(args["file_id"])["revision"]
            return {"ok": True, "result": {"state": "ready", "text": FILES[args["file_id"]]}}
        assert tool == "atlas_file_upload" and args["project_id"] == "synthetic-project"
        data = base64.b64decode(args["data"])
        uploads[args["upload_id"]] = data
        return {"ok": True, "result": {"ok": True, "file": {"id": "report-1", "uri": "hoard://atlas/file/report-1",
                                                            "revision": "sha256:" + sha256(data).hexdigest()}}}

    def chat(messages, **_):
        prompts.append(messages)
        ready = "ready" in messages[0]["content"]
        return {"ok": True, "json": {"status": "ready", "total": 5} if ready else {"status": "draft"}, "text": ""}

    svc = SimpleNamespace(config=SimpleNamespace(data_dir=tmp_path))
    svc._procedure_pairs = ProcedurePairs(tmp_path, call=call, chat=chat, route=route, background=False)
    svc.routed = routed
    return svc, uploads, prompts


def test_each_procedure_is_applied_checked_and_reported_once_per_request(tmp_path):
    svc, uploads, prompts = studio(tmp_path)
    receipt = call_tool(svc, "evaluate_procedure_pair", envelope())
    assert receipt["status"] == "done" and receipt["request_id"] == "synthetic-eval-1"
    report_ref = receipt["result"]
    data, = uploads.values()
    assert report_ref == {"uri": "hoard://atlas/file/report-1", "revision": "sha256:" + sha256(data).hexdigest()}
    case, = receipt["details"]["cases"]
    assert case["key"] == "sum" and case["left_pass"] is True and case["right_pass"] is False
    assert case["right_failed_checks"] == ["ready"]
    assert case["left_output"] == {**report_ref, "locator": "case:sum/left"}
    report = json.loads(data)
    assert report["cases"][0]["left"]["output"] == {"status": "ready", "total": 5}
    assert len(prompts) == 2 and prompts[0][1]["content"] == "2 + 3"
    assert {request_id for request_id, _ in svc.routed} == {"synthetic-eval-1"}
    assert [tool for _, tool in svc.routed].count("atlas_file_upload") == 1

    assert call_tool(svc, "evaluate_procedure_pair", envelope()) == receipt
    assert call_tool(svc, "family_delivery_get", {"request_id": "synthetic-eval-1"}) == receipt
    assert len(prompts) == 2 and len(uploads) == 1
    other = envelope(success=[])
    assert call_tool(svc, "evaluate_procedure_pair", other)["code"] == "request_mismatch"
    assert call_tool(svc, "family_delivery_get", {"request_id": "never"}) == {"status": "missing", "request_id": "never"}


def test_without_checks_the_expected_file_decides(tmp_path):
    svc, _, _ = studio(tmp_path)
    case, = call_tool(svc, "evaluate_procedure_pair", envelope("synthetic-eval-2", success=[]))["details"]["cases"]
    assert (case["left_pass"], case["right_pass"]) == (True, False)


def test_checks_and_a_project_that_is_not_atlas(tmp_path):
    assert check_passes({"items": ["a", "b"]}, {"field": "items", "op": "contains", "expected": "b"})
    assert check_passes({"n": 3}, {"field": "/n", "op": "gte", "expected": 2.5})
    assert not check_passes({"n": True}, {"field": "n", "op": "gte", "expected": 0})
    assert not check_passes({}, {"field": "x", "op": "contains", "expected": "y"})
    assert matches_expected({"text": "hola "}, "hola")
    svc, _, prompts = studio(tmp_path)
    wrong = envelope("synthetic-eval-3")
    wrong["project"]["uri"] = "hoard://kafka/document/x"
    assert call_tool(svc, "evaluate_procedure_pair", wrong) == {
        "status": "failed", "request_id": "synthetic-eval-3", "code": "atlas_project_missing", "retryable": False}
    assert prompts == []
