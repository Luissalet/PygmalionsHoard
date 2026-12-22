"""Datasets and models as things of the family, and a file that arrives turned into a dataset."""

import csv
import io
import json

import pytest

from pygmalion_hoard.errors import PygmalionError
from pygmalion_hoard.family_materials import columns_of, dataset_from_file, free_name
from pygmalion_hoard.hoard_link import fam_materials
from tests.conftest import call
from tests.helpers import chat_records


def test_the_columns_of_a_table_are_found_by_name_and_then_by_order():
    assert columns_of(["id", "Pregunta", "Respuesta", "tema"]) == {"prompt": "Pregunta", "response": "Respuesta"}
    assert columns_of(["id", "text", "date"]) == {"text": "text"}
    assert columns_of(["palabra", "definición"]) == {"prompt": "palabra", "response": "definición"}
    with pytest.raises(PygmalionError):
        columns_of(["a", "b", "c"])


def test_a_table_a_list_and_a_text_become_datasets(ctx, tmp_path):
    table = tmp_path / "tarjetas.csv"
    table.write_text("anverso;reverso\n" + "".join(f"Capital {i};Ciudad {i}\n" for i in range(30)), encoding="utf-8")
    made = call(ctx.svc, "dataset_from_file", path=str(table), title="Capitales: tema 1/2")
    assert made["dataset"]["name"] == "Capitales tema 1 2" and made["version"]["kind"] == "instruction" and made["version"]["records"] == 30
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"question": f"Q{i}", "answer": f"A{i}", "n": i} for i in range(25)]), encoding="utf-8")
    assert dataset_from_file(ctx.svc, str(rows))["version"]["records"] == 25
    chats = tmp_path / "chats.jsonl"
    chats.write_text("\n".join(json.dumps(r) for r in chat_records(22)), encoding="utf-8")
    assert dataset_from_file(ctx.svc, str(chats))["version"]["kind"] == "chat"
    prose = tmp_path / "relato.md"
    prose.write_text("\n\n".join(f"Párrafo {i}. " + "La casa estaba en silencio. " * 30 for i in range(20)), encoding="utf-8")
    assert dataset_from_file(ctx.svc, str(prose))["version"]["kind"] == "text"


def test_a_taken_name_gets_a_number(ctx, tmp_path):
    table = tmp_path / "x.csv"
    table.write_text("prompt,response\n" + "".join(f"p{i},r{i}\n" for i in range(3)), encoding="utf-8")
    assert [dataset_from_file(ctx.svc, str(table))["dataset"]["name"] for _ in range(3)] == ["x", "x 2", "x 3"]
    assert free_name(ctx.svc.store, "///") == "Conjunto"


def test_what_the_studio_has_is_listed_previewed_and_exported(client, ctx, tmp_path):
    made = ctx.svc.datasets.build({"name": "Voz", "sources": [{"type": "jsonl", "text": "\n".join(json.dumps(r) for r in chat_records(24))}]})
    weights = tmp_path / "small.gguf"
    weights.write_bytes(b"GGUF" + bytes(64))
    model = ctx.svc.store.create_artifact("gguf", "voz-q4", path=str(weights), size=68)
    things = client.get("/api/family/things").json()["things"]
    assert {t["uri"] for t in things} >= {f"hoard://pygmalion/dataset/{made['dataset']['id']}", f"hoard://pygmalion/model/{model['id']}"}
    uri = f"hoard://pygmalion/dataset/{made['dataset']['id']}"
    seen = client.get("/api/family/things/preview", params={"uri": uri}).json()
    assert seen.get("ok"), seen
    assert seen["blocks"][0]["columns"] and seen["blocks"][0]["total"] == 24
    version = client.get("/api/family/things/preview", params={"uri": f"hoard://pygmalion/dataset/{made['version']['id']}"}).json()
    assert version["blocks"][0]["total"] == 24, "the page of a version looks at its dataset"
    got = client.get("/api/family/material", params={"uri": uri, "type": "table/csv"})
    assert got.status_code == 200, got.text
    path = got.json().get("path")
    body = open(path, encoding="utf-8").read() if path else got.json()["text"]
    head, *rows = list(csv.reader(io.StringIO(body)))
    assert head == ["prompt", "response"] and len(rows) == 24 and all(rows[0])
    file = client.get("/api/family/material", params={"uri": f"hoard://pygmalion/model/{model['id']}", "type": "model/gguf"}).json()
    assert file["path"] == str(weights)
    assert client.get("/api/family/things/preview", params={"uri": "hoard://pygmalion/model/nope"}).status_code == 404


def test_the_manifest_declares_only_what_the_studio_does():
    manifest = json.loads(open("faustus-plugin.json", encoding="utf-8").read())
    declared = fam_materials.read_declaration(manifest["x-family"], app="pygmalion")
    assert not declared.get("errors") and [t["kind"] for t in declared["things"]] == ["dataset", "model"]
