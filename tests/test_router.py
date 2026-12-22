"""The model that chooses the assistant's tools: reading what the assistant keeps, a training, putting it in place and going back."""

from __future__ import annotations

import gzip
import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from pygmalion_hoard.errors import PygmalionError
from pygmalion_hoard.router import lab, source, writer
from pygmalion_hoard.workers import train_router as worker
from tests.conftest import build_services, call, finish

WORKER = Path(worker.__file__)
TOOLS = [{"id": f"mcp__{app}__{name}", "app": app.title(), "text": f"{app.title()} · {name.replace('_', ' ')} · {about} · name, when"}
         for app, name, about in (("ledger", "add_entry", "Write down an expense. Apuntar un gasto."), ("ledger", "month_total", "What was spent in a month. Total del mes."),
                                  ("atlas", "find_flight", "Look for flights between two cities. Buscar vuelos."), ("atlas", "save_trip", "Keep a trip with its days. Guardar un viaje."),
                                  ("cook", "find_recipe", "Recipes with what there is at home. Buscar recetas."), ("cook", "shopping_list", "What has to be bought. Lista de la compra."))]


def assistant(root: Path, asked: int = 30, model: bool = True) -> Path:
    """The data folder of an invented assistant: its tools, the requests it solved and the chats they come from."""
    place = root / "tool_router"
    place.mkdir(parents=True)
    (place / source.TOOLS).write_text(json.dumps(TOOLS), encoding="utf-8")
    with sqlite3.connect(root / source.CHATS) as chats, sqlite3.connect(place / source.ASKED) as db:
        chats.execute("CREATE TABLE chat_messages (id TEXT PRIMARY KEY, role TEXT, content TEXT)")
        db.execute("CREATE TABLE asked (key TEXT PRIMARY KEY, owner TEXT, message_id TEXT, at TEXT, tools TEXT, model TEXT, vector BLOB)")
        for i in range(asked):
            tool = TOOLS[i % len(TOOLS)]
            text = f"{tool['text'].split(' · ')[1]} número {i}"
            chats.execute("INSERT INTO chat_messages VALUES (?, 'user', ?)", (f"m{i}", json.dumps([{"type": "text", "text": text}]) if i % 2 else text))
            db.execute("INSERT INTO asked VALUES (?, 'ana', ?, ?, ?, 'x', x'00')", (f"k{i}", f"m{i}", f"2026-11-{1 + i // 2:02d}T10:00:{i:02d}", json.dumps([tool["id"]])))
        db.execute("INSERT INTO asked VALUES ('gone', 'ana', 'deleted', '2026-11-30T00:00:00', '[]', 'x', x'00')")
    if model:
        for name in source.MODEL_FILES:
            (place / name).write_text(json.dumps({"id": "first"}) if name == "encoder.json" else "{}", encoding="utf-8")
    return place


@pytest.fixture
def studio(tmp_path):
    place = assistant(tmp_path / "faustus")
    c = build_services(tmp_path)
    c.svc.settings.set({"router.folder": str(place.parent)})
    c.place = place
    yield c
    c.svc.stop()


def test_the_requests_are_read_with_their_text_and_only_while_their_chat_exists(tmp_path):
    place = assistant(tmp_path / "data", asked=4)
    rows = source.asked(place)
    assert [r["text"] for r in rows] == ["add entry número 0", "month total número 1", "find flight número 2", "save trip número 3"]
    assert source.count_asked(place) == 5
    with pytest.raises(sqlite3.OperationalError):
        source.read_only(place / source.ASKED).execute("DELETE FROM asked")


def test_a_training_is_kept_measured_and_put_in_place_and_can_be_undone(studio):
    svc = studio.svc
    view = call(svc, "router_view")
    assert (view["tools"], view["asked"], view["in_use"], view["trainings"]) == (6, 31, {"id": "first", "training": ""}, [])
    job = finish(svc, call(svc, "router_train", write=0))
    assert job["state"] == "done", job["error"]
    first = job["result"]["name"]
    assert job["result"]["placed"] is True and job["result"]["learned"]["asked"] == 30
    view = call(svc, "router_view")
    assert view["in_use"] == {"id": f"tool-router-{first}", "training": first} and view["trainings"][0]["in_use"] and view["can_go_back"]
    folder = Path(job["job_dir"])
    assert not (folder / "asked.jsonl").exists() and not (folder / "lessons.jsonl").exists()       # the person's texts do not stay behind
    second = finish(svc, call(svc, "router_train", write=0, use=False))["result"]
    assert second["placed"] is False and second["name"] != first and second["from"] == f"tool-router-{first}"
    assert call(svc, "router_use", training="before")["in_use"]["id"] == "first"
    assert call(svc, "router_use", training=second["name"])["in_use"]["training"] == second["name"]
    with pytest.raises(PygmalionError):
        call(svc, "router_use", training="another")


def test_the_oldest_trainings_go_and_the_one_in_use_stays(studio):
    names = [finish(studio.svc, call(studio.svc, "router_train", write=0, use=not i))["result"]["name"] for i in range(lab.KEEP + 3)]
    kept = [r["name"] for r in studio.svc.router.trainings()]
    assert names[0] in kept and names[-1] in kept and names[1] not in kept and len(kept) == lab.KEEP + 1


def test_the_teacher_writes_for_the_tools_nobody_asked_for(tmp_path):
    place = assistant(tmp_path / "faustus", asked=2)
    seen = []

    def teacher(messages, _limit):
        seen.append(messages[1]["content"])
        ways = [line.split(". ", 1)[1] for line in messages[1]["content"].splitlines() if line[:1].isdigit()]
        tools = [line for line in messages[1]["content"].splitlines() if line[1:2] == ")"]
        return "\n".join(f"## {chr(65 + i)}\n" + "\n".join(f"{n}. " + (f"ANTES: uno >>> AHORA: otro {n}" if ">>>" in w else f"petición {n}") for n, w in enumerate(ways, 1)) for i in range(len(tools)))

    c = build_services(tmp_path, teacher=teacher)
    try:
        c.svc.settings.set({"router.folder": str(place)})
        done = finish(c.svc, call(c.svc, "router_train", write=10))
        assert done["result"]["wrote"] == 4 * len(writer.WAYS) and len(seen) == 2           # one question per app
        with gzip.open(c.svc.router.root / done["result"]["name"] / source.LESSONS, "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        assert {r["t"][0] for r in rows} == {t["id"] for t in TOOLS[2:]} and any(r.get("c") for r in rows)
    finally:
        c.svc.stop()


def test_without_the_assistant_or_a_model_it_says_what_is_missing(ctx, tmp_path):
    assert call(ctx.svc, "router_view")["folder"] == ""
    with pytest.raises(PygmalionError) as none:
        call(ctx.svc, "router_train")
    assert none.value.key == "router_no_assistant"
    ctx.svc.settings.set({"router.folder": str(assistant(tmp_path / "bare", model=False))})
    with pytest.raises(PygmalionError) as base:
        call(ctx.svc, "router_train")
    assert base.value.key == "router_no_base" and lab.BASE in base.value.hint


def test_the_assistant_beside_the_app_is_found(tmp_path):
    place = assistant(tmp_path / "Faustus" / "data")
    assert source.beside(tmp_path) == place and source.beside(tmp_path / "nowhere") is None


def test_the_newest_requests_and_a_slice_of_the_written_ones_are_kept_apart():
    asked = [{"at": f"2026-11-{i:02d}", "text": f"gasto {i}", "tools": [TOOLS[0]["id"]]} for i in range(1, 31)]
    written = [{"t": [TOOLS[i % 3]["id"]], "a": "", "q": f"petición {i}", "s": "es"} for i in range(200)] + [{"t": [], "q": f"hola {i}"} for i in range(40)]
    rows = worker.Lessons(TOOLS, written, asked, 1)
    assert [r[1] for r in rows.kept["asked"]] == [f"gasto {i}" for i in range(25, 31)]
    assert (len(rows.kept["written"]), len(rows.kept["talk"]), len(rows.asked)) == (10, 4, 24)
    learned = {r[1] for r in rows.training()}
    assert not learned & {r[1] for part in rows.kept.values() for r in part}
    assert {r[0][0] for r in rows.alone} == {3, 4, 5}                                      # these teach with their own text
    again = worker.Lessons(TOOLS, [{"t": ["mcp__another-id__add_entry"], "a": "Ledger", "q": "apunta 20 euros"}], [], 1)
    assert again.written[0][0] == (0,)                                                     # the app connected again, under another id


def test_the_real_worker_teaches_writes_and_reads_back_the_same_model(tmp_path):
    """A tiny encoder with invented weights, on the CPU: from the empty graph to a model that the runtime opens, and from that one again."""
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    onnx, runtime, tokenizers = pytest.importorskip("onnx"), pytest.importorskip("onnxruntime"), pytest.importorskip("tokenizers")
    import numpy as np
    graph = onnx.load(str(lab.GRAPH))
    wide = {i.name: i for i in graph.graph.initializer}
    assert not any(worker.OURS.match(name) for name in wide)                               # the graph in the repository carries no weights
    torch.manual_seed(1)
    calls = dict(zip((t["id"] for t in TOOLS), ("alfa", "beta", "gamma", "delta", "kappa", "omega")))       # how people ask for each one: nothing in the tool says it
    words = sorted({w for t in TOOLS for w in t["text"].lower().replace("·", " ").replace(",", " ").replace(".", " ").split()} | set(calls.values()))
    pieces = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(["[PAD]", "[UNK]", *words])}, unk_token="[UNK]"))
    pieces.normalizer, pieces.pre_tokenizer = tokenizers.normalizers.Lowercase(), tokenizers.pre_tokenizers.Whitespace()
    base = tmp_path / "base"
    config = transformers.AutoConfig.for_model("modernbert", vocab_size=len(words) + 2, hidden_size=384, intermediate_size=1152 // 2, num_hidden_layers=4, num_attention_heads=6, pad_token_id=0,
                                               max_position_embeddings=512, **json.loads(lab.START.read_text(encoding="utf-8")).get("shape", {}))
    transformers.AutoModel.from_config(config).save_pretrained(base)
    pieces.save(str(base / "tokenizer.json"))
    rng = random.Random(1)
    (tmp_path / source.TOOLS).write_text(json.dumps(TOOLS), encoding="utf-8")
    source.write_rows(tmp_path / "asked.jsonl", [{"at": f"2026-11-{i:02d}", "text": f"{rng.choice(words)} {calls[t['id']]}", "tools": [t["id"]]} for i, t in enumerate(TOOLS * 5)])
    source.write_rows(tmp_path / "lessons.jsonl", [{"t": [t["id"]], "q": f"{calls[t['id']]} {rng.choice(words)}", "s": "es"} for t in TOOLS for _ in range(30)])

    def run(name: str, **more) -> dict:
        args = {"tools": str(tmp_path / source.TOOLS), "asked": str(tmp_path / "asked.jsonl"), "lessons": str(tmp_path / "lessons.jsonl"), "out": str(tmp_path / name), "id": name, "epochs": 4,
                "lr": 1e-3, "batch": 32, "device": "cpu", **more}
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(args), encoding="utf-8")
        out = subprocess.run([sys.executable, str(WORKER), "--args", str(path)], capture_output=True, text=True, encoding="utf-8", timeout=600)
        events = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
        assert events[-1]["event"] == "done", (events[-1], out.stderr[-2000:])
        return next(e["data"] for e in events if e["event"] == "result")

    first = run("one", base=str(base), graph=str(lab.GRAPH), settings=str(lab.START))
    assert first["better"] and first["after"]["asked"]["at_1"] > first["before"]["asked"]["at_1"]
    second = run("two", epochs=1, lr=1e-5, start=str(tmp_path / "one"), settings=str(tmp_path / "one" / "router.json"))
    assert abs(second["before"]["asked"]["at_1"] - first["after"]["asked"]["at_1"]) <= 0.2          # it starts from what the first one had learned
    args = {"start": str(tmp_path / "two")}
    encoder = worker.Encoder(args, "cpu")
    texts = [t["text"] for t in TOOLS]
    session = runtime.InferenceSession(str(tmp_path / "two" / "model.onnx"), providers=["CPUExecutionProvider"])
    for text in texts:
        ids = np.array([pieces.encode(text).ids], dtype=np.int64)
        got = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
        assert float(got @ encoder.all([text], 160)[0].numpy()) > 0.97
