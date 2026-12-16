"""The tournament of agent harnesses: duels, standings, repeated trials, notes and the report files, over invented job folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from galton_hoard.errors import GaltonError
from galton_hoard.tournament import report, table


def _trial(jobs: Path, job: str, task: str, passed: bool | None, *, minute: int = 0, version: str = "1.2.3", error: str = "", checksum: str = "same", tokens: int = 100):
    folder = jobs / job / f"{task}__x{minute}"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"2030-01-01T10:{minute:02d}:00Z"
    (folder / "result.json").write_text(json.dumps({
        "task_name": f"set/{task}", "trial_name": folder.name, "task_checksum": checksum + task, "config": {"timeout_multiplier": 1.0, "agent_timeout_multiplier": 4.0},
        "agent_info": {"name": "a", "version": version, "model_info": {"name": "tiny"}}, "agent_result": {"n_input_tokens": tokens, "n_output_tokens": tokens},
        "verifier_result": {"rewards": {"reward": 1.0 if passed else 0.0}} if passed is not None else None,
        "exception_info": {"exception_type": error} if error else None, "started_at": "2030-01-01T10:00:00Z", "finished_at": stamp,
        "agent_execution": {"started_at": "2030-01-01T10:00:00Z", "finished_at": "2030-01-01T10:02:00Z"}}), encoding="utf-8")


@pytest.fixture
def bench(svc, tmp_path):
    """Two rivals. Against alpha the focus wins everything; against beta it is ahead in total and loses one benchmark."""
    jobs = tmp_path / "jobs"
    for task, focus_one, focus_two, alpha, beta in (("t1", 1, 1, 0, 1), ("t2", 1, 1, 1, 0), ("t3", 1, 1, 0, 0)):
        _trial(jobs, "R1d1-tb2-mine", task, bool(focus_one), version="aaa111+x")
        _trial(jobs, "R1d2-tb2-mine", task, bool(focus_two), version="bbb222+x")
        _trial(jobs, "base-tb2-alpha", task, bool(alpha))
        _trial(jobs, "base-tb2-beta", task, bool(beta), tokens=0)
    for job, passed in (("R1d1-swev-mine", True), ("R1d2-swev-mine", False), ("base-swev-alpha", True), ("base-swev-beta", True)):
        _trial(jobs, job, "fix-1", passed, version="bbb222+x" if "R1d2" in job else "1.2.3", tokens=0 if "beta" in job else 100)
    svc.settings.set_many({"agentbench.jobs_dir": str(jobs), "tournament.focus": "mine", "tournament.rival_jobs": ["base-*-{rival}*"],
                           "tournament.duels": ["R1d1 = alpha | v1", "R1d2 = beta | v2", "# R9d9 = off", "not a duel"]})
    return jobs


def test_a_duel_is_won_only_without_losing_a_benchmark(svc, bench):
    data = svc.tournament.table()
    first, second = data["duels"]
    assert (first["total"]["focus"], first["total"]["rival"], first["total"]["n"], first["outcome"]) == (4, 2, 4, "won")
    assert (second["total"]["focus"], second["total"]["rival"], second["outcome"], second["lost_benchmarks"]) == (3, 2, "not_won", ["swev"])
    assert [(s["rival"], s["streak"], s["eliminated"]) for s in data["standings"]] == [("alpha", 1, False), ("beta", 0, False)]
    assert data["unreadable_lines"] == ["not a duel"] and data["state"] == "running"
    assert first["checks"] == {"same_task_files": 4, "different_task_files": [], "models": ["tiny"], "time_limits": [4.0]}
    mine = next(h for h in data["harnesses"] if h["focus"])
    assert mine["duel"] == "R1d2" and mine["spread"] == [3, 4]                          # the last complete pass, not the best one


def test_two_wins_in_a_row_put_a_rival_out_and_one_lost_benchmark_breaks_the_streak(svc, bench):
    for task in ("t1", "t2", "t3"):
        _trial(bench, "R2d1-tb2-mine", task, True, version="ccc")
    _trial(bench, "R2d1-swev-mine", "fix-1", True, version="ccc")
    svc.settings.set_many({"tournament.duels": ["R1d1 = alpha", "R2d1 = alpha"]})
    data = svc.tournament.table()
    assert data["standings"][0]["eliminated_in"] == "R2d1" and data["state"] == "finished"
    assert report.facts(data)["headline"] == "Mine ha ganado a todos los arneses (1 de 1)"
    assert table.standings([{**d, "outcome": "not_won"} if d["id"] == "R2d1" else d for d in data["duels"]], ["alpha"], 2)[0]["streak"] == 0


def test_the_last_verdict_counts_repeats_are_declared_and_infrastructure_failures_are_left_out(svc, bench):
    _trial(bench, "base-tb2-alpha-again", "t1", True, minute=30)
    _trial(bench, "base-tb2-beta-again", "t3", None, minute=31, error="NetworkConnectionError")
    data = svc.tournament.table()
    first, second = data["duels"]
    assert first["total"]["rival"] == 3 and [a["passed"] for a in first["repeats"]["rival"][0]["attempts"]] == [False, True]
    assert second["left_out"]["rival"] == 1 and second["complete"]
    text = " ".join(report.facts(data)["method"])
    assert "alpha, t1: 2 ensayos con veredicto (fallo, acierto)" in text and "contenedor: 1. Se repitieron" in text
    assert "beta (su adaptador no los informa)" in text


def test_an_unfinished_pass_is_running_and_compares_only_shared_tasks(svc, bench):
    (bench / "R1d2-tb2-mine/t2__x0/result.json").unlink()
    second = svc.tournament.table()["duels"][1]
    assert second["outcome"] == "running" and second["pending"] == {"focus": 1, "rival": 0} and second["total"]["n"] == 3


def test_notes_are_printed_and_give_a_second_score_next_to_the_official_one(svc, bench):
    from evaluation_tests.conftest import tool
    note = tool(svc, "tournament_note", text="El lanzador falló en t2.", duel="R1d2", tasks=["t2"], exclude=True)
    data = tool(svc, "tournament_table", lang="es")
    second = data["duels"][1]
    assert second["total"]["focus"] == 3 and (second["without_noted"]["focus"], second["without_noted"]["rival"], second["without_noted"]["excluded"]) == (2, 2, 1)
    assert table.short("org__repo-1") == "repo-1" == table.short("repo-1")
    assert data["report"]["notes"] == ["R1d2: El lanzador falló en t2.", "R1d2 sin las tareas anotadas (1): Mine 2–2 beta, sobre 3."] and "grid" not in data
    with pytest.raises(GaltonError):
        tool(svc, "tournament_note_remove", id=note["id"])
    with pytest.raises(GaltonError) as err:
        tool(svc, "tournament_note", text="Otra.", duel="R1d2", tasks=["t2", "nope"], exclude=True)
    assert err.value.params == {"tasks": "nope"}
    tool(svc, "tournament_note_remove", id=note["id"], confirm=True)
    assert svc.tournament.notes() == []


def test_the_report_prints_the_losses_and_escapes_names(svc, bench, tmp_path):
    from evaluation_tests.conftest import tool
    svc.tournament.note_save(text="<b>nota</b>")
    page = svc.tournament.content("html", "es").decode("utf-8")
    assert "Dónde pierde Mine" in page and "fix-1" in page and "pierde SWE-bench Verified" in page and "&lt;b&gt;nota" in page
    assert "<script" not in page and "http" not in page.split("</style>")[1]
    assert "Where Mine loses" in svc.tournament.content("md", "en").decode("utf-8")
    done = tool(svc, "tournament_export", format="csv", folder=str(tmp_path / "out"))
    rows = Path(done["path"]).read_text(encoding="utf-8-sig").splitlines()
    assert rows[0].startswith("duel,harness,build") and any(r.startswith("R1d2,beta,1.2.3,total,2,4") for r in rows)
    with pytest.raises(GaltonError):
        svc.tournament.export("html", folder="relative")


def test_without_duels_the_tool_says_what_to_configure(svc):
    with pytest.raises(GaltonError) as err:
        svc.tournament.table()
    assert err.value.key == "tn_no_duels"


@pytest.mark.parametrize("text,short", [("2.1.347", "2.1.347"), ("abc123+f00", "abc123"), ("Warning: rate limit\nAgent v1.0.4 (2030.1.2)\nPython: 3.14.9", "1.0.4"), ("", "")])
def test_version_names_are_short(text, short):
    assert table.version_of(text) == short
