"""The reviewer: what it reads of the board (nothing from the future), how it cuts it, and how it answers about a new delivery."""

from __future__ import annotations

import json
import subprocess

import pytest

from pygmalion_hoard.agent_tools import call_tool
from pygmalion_hoard.errors import PygmalionError
from pygmalion_hoard.reviews import diffs, features, linear, reasons, render, source
from tests.boards import DAY, START, make_board


@pytest.fixture
def board(tmp_path):
    return make_board(tmp_path / "agora.db")


@pytest.fixture
def lab(ctx, board):
    """The app with an experiment made from the invented board; the comparison runs in the evaluation module's own code."""
    from galton_hoard.verdicts import metrics
    ctx.svc.settings.set({"reviews.board": str(board)})
    ctx.svc.galton.call = lambda tool, a: metrics.compare(a["cases"], a["systems"], baseline=a["baseline"], precision=a["precision"], rounds=80)
    ctx.svc.reviews.build({"name": "prueba"})
    return ctx.svc


def rows_of(path, **kwargs):
    db = source.connect(path)
    try:
        return source.deliveries(db, **kwargs)
    finally:
        db.close()


def test_a_delivery_carries_nothing_written_after_it(board):
    rows = rows_of(board)
    first = next(r for r in rows if r["revision"] == 1 and r["label"] == 1)
    second = next(r for r in rows if r["task"] == first["task"] and r["revision"] == 2)
    for r in rows:
        seen = json.dumps([r[k] for k in ("task_title", "task_body", "task_acceptance", "text", "blocks", "previous")]) if r["revision"] == 1 else ""
        assert "FINAL BODY" not in seen and "LATE NOTE" not in seen and "Falta una prueba" not in seen
    assert first["task_body"] == f"Body {first['task']}" and first["previous"] == []
    assert second["label"] == 0 and [v["verdict"] for v in second["previous"]] == ["changes"], "the earlier round was already written"
    text = render.delivery_text(first)
    assert "Falta una prueba" not in text and "Falta una prueba" in render.delivery_text(second)


def test_the_database_is_opened_read_only(board):
    db = source.connect(board)
    with pytest.raises(Exception, match="readonly"):
        db.execute("DELETE FROM tasks")
    db.close()


def test_parts_go_in_time_order_and_share_no_task(board):
    parts = source.split_by_time(rows_of(board), 0.2, 0.2)
    tasks = {k: {r["task"] for r in v} for k, v in parts.items()}
    assert not tasks["train"] & tasks["valid"] and not (tasks["train"] | tasks["valid"]) & tasks["test"]
    assert max(r["decided"] for r in parts["train"]) < min(r["created"] for r in parts["valid"])
    assert max(r["decided"] for r in parts["valid"]) < min(r["created"] for r in parts["test"])


def test_rates_only_count_verdicts_already_written(board):
    rows = rows_of(board)
    table = features.rate_tables(rows)["owner"]
    assert table.at("careless", START)[1] == 0
    middle = START + 80 * DAY / 4
    known = [r for r in rows if r["owner"] == "careless" and r["decided"] < middle]
    assert table.at("careless", middle)[1] == len(known)


def test_the_history_in_words_says_what_the_numbers_count(board):
    rows = rows_of(board)
    tables = features.rate_tables(rows)
    r = next(x for x in rows if x["owner"] == "careless" and x["created"] > START + 80 * DAY / 4)
    known = [x for x in rows if x["owner"] == "careless" and x["decided"] < r["created"]]
    line = features.history_line(r, tables)
    assert f"autor {sum(x['label'] for x in known)} de {len(known)}" in line and "todos " in line
    assert "autor nuevo" in features.history_line({**r, "owner": "nobody yet"}, tables)


def test_routine_approvals_are_told_apart():
    verdict = {"verdict": "approve", "author": "x", "created": 10.0, "revision": 1}
    r = {"id": "1r1", "created": 0.0, "verdicts": [{**verdict, "text": "Integrated in main."}]}
    source.outcome(r, set(), source.collections.Counter())
    assert r["routine"] and "short" in r["flags"]
    r = {"id": "1r1", "created": -900.0, "verdicts": [{**verdict, "text": "I ran the suite on a clean copy and read the whole change. " * 5}]}
    source.outcome(r, set(), source.collections.Counter())
    assert not r["routine"]


def test_a_verdict_given_after_reading_the_note_is_marked(tmp_path):
    import sqlite3
    path = make_board(tmp_path / "agora.db", n=12)
    db = sqlite3.connect(path)
    db.execute("INSERT INTO messages(id,thread_id,author,kind,body,mentions,created) VALUES(-1,3,'revisor','system','Probable cambio','[]',0)")
    first = db.execute("SELECT id FROM messages WHERE thread_id=3 AND kind='proposal' ORDER BY id").fetchone()[0]
    db.execute("UPDATE messages SET id=id+1000 WHERE id>?", (first,))
    db.execute("UPDATE messages SET id=? WHERE id=-1", (first + 500,))
    db.commit(), db.close()
    marked = [r["id"] for r in rows_of(path) if "noted" in r["flags"]]
    assert marked == ["3r1"]


def test_the_brief_keeps_what_is_asked_for():
    text = "# Changes\nThe suite passes and the author is right.\n- Falta una prueba de la exportación en shop/export.py.\n- The docs are fine."
    assert reasons.brief(text).startswith("Falta una prueba de la exportación")
    assert reasons.kinds(text)[0] == "tests"


def test_changes_are_read_from_git_also_after_a_rewrite(tmp_path):
    repo = tmp_path / "shop"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b.c", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (repo / "export.py").write_text("def export():\n    return 1\n")
    git("add", "."), git("commit", "-qm", "Export the shop")
    head, gone = git("rev-parse", "HEAD"), "1234567890" * 4
    (repo / ".git" / "filter-repo").mkdir()
    (repo / ".git" / "filter-repo" / "commit-map").write_text(f"old new\n{gone} {head}\n")
    cache = tmp_path / "cache" / "diffs.jsonl.gz"
    got = diffs.collect({head[:9], gone, "deadbeef00"}, [repo], cache)
    assert got["cited"] == 3 and got["missing"] == 1
    records = [{"commits": [gone]}, {"commits": ["deadbeef00"]}]
    assert diffs.attach(records, [cache]) == 1
    change = records[0]["changes"][0]
    assert change["num"] == [["2", "0", "export.py"]] and "+def export():" in change["patch"] and change["msg"] == "Export the shop"
    assert "export.py" in render.patch_text(records[0]["changes"], 2000)
    assert diffs.collect({gone}, [repo], cache)["found"] == {}, "what is in the cache is not read again"


def test_the_logistic_finds_the_signal_and_explains_itself():
    X = [[i % 2, (i * 7) % 5] for i in range(200)]
    y = [1 if a and i % 10 else 0 for i, (a, _b) in enumerate(X)]
    model = linear.fit(X, y)
    assert linear.predict(model, [[1, 2]])[0] > 0.8 > 0.2 > linear.predict(model, [[0, 2]])[0]
    assert linear.pushes(model, [1, 2])[0] > abs(linear.pushes(model, [1, 2])[1])


def test_from_the_board_to_a_note_on_a_new_delivery(lab):
    view = call_tool(lab, "reviews_view", {})
    assert view["summary"]["parts"]["test"]["n"] > 20 and view["systems"] == []
    lab.reviews.baselines("prueba")
    report = call_tool(lab, "reviews_report", {})
    by_name = {s["name"]: s for s in report["systems"]}
    assert report["baseline"] == "números" and by_name["números"]["values"]["auroc"]["value"] > 0.7
    listed = call_tool(lab, "reviews_view", {"system": "números", "limit": 5})["cases"]
    assert [c["score"] for c in listed] == sorted((c["score"] for c in listed), reverse=True)
    shown = call_tool(lab, "reviews_view", {"case": listed[0]["id"]})
    assert set(shown["said"]) == {"números", "números sin historial", "siempre igual"}
    assert call_tool(lab, "reviews_predict", {"task": 161})["enabled"] is False, "nobody has been chosen yet"
    with pytest.raises(PygmalionError):
        call_tool(lab, "reviews_serve", {"system": "vector del texto"})
    assert call_tool(lab, "reviews_serve", {"system": "números"})["enabled"] is True
    said = call_tool(lab, "reviews_predict", {"task": 161})
    assert said["revision"] == 1 and 0 < said["probability"] < 1 and said["why"], said
    assert {"why_no_commit", "why_pending", "why_author"} & {w["key"] for w in said["why"]}
    assert call_tool(lab, "reviews_view", {})["in_use"] == {"answers": 1, "reviewed": 0, "came_back": 0, "warned": 0, "right": 0, "precision": None, "recall": None}
    early = call_tool(lab, "reviews_predict", {"task": 100, "revision": 1})
    used = call_tool(lab, "reviews_view", {})["in_use"]
    assert used["reviewed"] == 1 and used["warned"] == int(early["changes"])
    assert call_tool(lab, "reviews_serve", {"enabled": False})["enabled"] is False
    assert call_tool(lab, "reviews_predict", {"task": 161}) == {"enabled": False, "system": "números"}
    blended = lab.reviews.blend("prueba", ["números", "siempre igual"])
    assert blended["kind"] == "blend"


def test_the_board_of_the_hub_beside_is_used_when_none_is_set(ctx, tmp_path):
    family = tmp_path / "family"
    (family / "Hoard Hub" / "data").mkdir(parents=True)
    made = make_board(family / "Hoard Hub" / "data" / "agora.db")
    lab = ctx.svc.reviews
    lab.near = family
    assert lab.places() == {"board": str(made), "repos": [str(family)]}
    assert call_tool(ctx.svc, "reviews_view", {})["places"]["board"] == str(made), "the screen fills the form in before anything is read"
    ctx.svc.settings.set({"reviews.board": str(tmp_path / "other.db")})
    assert lab.places() == {"board": "", "repos": []}
    lab.near = None
    ctx.svc.settings.set({"reviews.board": ""})
    with pytest.raises(PygmalionError):
        lab.build({"name": "x"})


def test_a_large_model_is_asked_about_a_fixed_sample(lab, monkeypatch):
    import httpx

    from galton_hoard.logitjudge import scorers
    from pygmalion_hoard import runners

    def serve(request):
        body = json.loads(request.content)
        asked = body["messages"][1]["content"]
        assert "PROBABILIDAD:" in asked and "logprobs" not in body
        return httpx.Response(200, json={"choices": [{"message": {"content": f"No commit is cited, 90 lines.\nPROBABILIDAD: {80 if 'COMMITS: ninguno' in asked else 15}"}}]})

    real = httpx.Client
    monkeypatch.setattr(scorers.httpx, "Client", lambda **k: real(transport=httpx.MockTransport(serve)))
    args = {"what": "server", "server": {"url": "http://127.0.0.1:9", "model": "big", "mode": "number"}, "sample": 20, "wait_s": 20}
    lab.jobs.deps.reviews = lab.reviews
    job = lab.ops.reviews_score("prueba", "server", server=args["server"], sample=20)["job"]
    context = runners.Runners(lab.jobs.deps)
    fake = type("Ctx", (), {"params": lab.store.job(job["id"])["params"], "cancel": __import__("threading").Event(), "check_cancel": lambda s: None, "progress": lambda s, **k: None})()
    kept = context.reviews_score(fake)["systems"][0]
    said = lab.reviews.system("prueba", kept["name"])["scores"]
    assert kept["n"] == 20 and set(said.values()) <= {0.8, 0.15}
    again = context.reviews_score(fake)["systems"][0]
    assert set(lab.reviews.system("prueba", again["name"])["scores"]) == set(said), "always the same deliveries"
    assert runners.written_share(real(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "I can not say"}}]}))), "http://x", "m", [], 10) is None


def test_a_trained_reviewer_answers_through_its_server(lab):
    import math

    import httpx

    from pygmalion_hoard.reviews.serving import ask_server
    seen = []

    def serve(request):
        seen.append(json.loads(request.content))
        top = [{"token": "B", "logprob": math.log(0.6)}, {"token": "A", "logprob": math.log(0.2)}]
        return httpx.Response(200, json={"choices": [{"message": {"content": "B\nFalta la prueba de la exportación."}, "logprobs": {"content": [{"token": "B", "logprob": -0.5, "top_logprobs": top}]}}]})

    held = lab.reviews.records("prueba", ("valid", "test"))
    lab.reviews.save_scores("prueba", "entrenado", {r["id"]: 0.7 if r["y"] else 0.3 for r in held}, {"kind": "model", "artifact": "a_x", "history": True})
    lab.reviews.baselines("prueba")
    call_tool(lab, "reviews_report", {})
    call_tool(lab, "reviews_serve", {"system": "entrenado"})
    with pytest.raises(PygmalionError, match="no model process"):
        call_tool(lab, "reviews_predict", {"task": 161})
    lab.settings.set({"reviews.model_url": "http://127.0.0.1:8100/v1"})
    lab.reviewer.ask_model = ask_server(lab.settings, lambda: httpx.Client(transport=httpx.MockTransport(serve)))
    said = call_tool(lab, "reviews_predict", {"task": 161})
    assert said["reason"] == "Falta la prueba de la exportación." and said["probability"] > 0.5 and said["changes"]
    assert "HISTORIAL" in seen[0]["messages"][1]["content"] and "Pending: the export" in seen[0]["messages"][1]["content"]


def test_the_training_records_never_hold_the_test_part(lab):
    test_ids = {r["id"] for r in lab.reviews.records("prueba", ("test",))}
    given = list(lab.reviews.training_records("prueba"))
    assert not {g["_meta"]["source"].rsplit(" ", 1)[1] for g in given} & test_ids
    assert {g["messages"][-1]["content"][0] for g in given} == {"A", "B"}
    version = lab.datasets.build({"name": "revisor", "sources": [{"type": "reviews", "experiment": "prueba"}]})["version"]
    assert version["eval"] == len(lab.reviews.records("prueba", ("valid",))), "the cut by date is kept"
    told = next(iter(lab.reviews.training_records("prueba", history=True)))["messages"][1]["content"]
    assert told.startswith("<<<\nHISTORIAL") and "HISTORIAL" not in given[0]["messages"][1]["content"]
    everything = lab.datasets.build({"name": "revisor todo", "sources": [{"type": "reviews", "experiment": "prueba", "everything": True}], "split": {"eval_pct": 0, "min_eval": 0}})["version"]
    assert everything["eval"] == 0 and everything["train"] == version["train"] + version["eval"]
