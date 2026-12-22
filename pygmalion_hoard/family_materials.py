"""What the studio has and hands over: datasets and models (``docs/commons/materials`` of the Hub), and a file that arrives turned into a dataset."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Optional

from .datasets.formats import detect_kind, kind_of, status_of, strip_meta, with_meta
from .datasets.sources import _read_text_file
from .errors import PygmalionError
from .hoard_link import fam_materials as fm
from .hoard_link import paths

#: what each kind of artifact is, for the person
KINDS = {"base": "Modelo base", "adapter": "Adaptador entrenado", "merged": "Modelo fusionado", "gguf": "Modelo GGUF", "ollama": "Modelo de Ollama"}
#: the columns a table is read by, in the order they are tried
PROMPT = ("prompt", "pregunta", "question", "instruction", "instrucción", "instruccion", "entrada", "input", "front", "anverso")
RESPONSE = ("response", "respuesta", "answer", "completion", "output", "salida", "back", "reverso")
TEXT = ("text", "texto", "content", "contenido", "body", "cuerpo")


def _n(value: Any) -> str:
    return f"{int(value or 0):,}".replace(",", ".")


# ---- a file that arrives ------------------------------------------------------------------------------------------

def columns_of(names: list[str]) -> dict[str, str]:
    """Which column is the prompt and which the response, or which one is the text. By name; with exactly two columns, by order."""
    known = {str(n).strip().lower(): n for n in names if str(n or "").strip()}
    first = lambda options: next((known[o] for o in options if o in known), None)  # noqa: E731
    prompt, response, text = first(PROMPT), first(RESPONSE), first(TEXT)
    if prompt and response:
        return {"prompt": prompt, "response": response}
    if text:
        return {"text": text}
    if len(known) == 1:
        return {"text": next(iter(known.values()))}
    if len(known) == 2:
        one, two = known.values()
        return {"prompt": one, "response": two}
    raise PygmalionError("invalid", "file_columns_unclear", columns=", ".join(str(n) for n in names))


def source_of(svc: Any, path: str) -> dict[str, Any]:
    """The dataset source that reads this file. A table that already comes in one of the studio's own shapes is left as it is."""
    file = Path(paths.clean_user_path(path))
    suffix = file.suffix.lower()
    if suffix not in (".csv", ".tsv", ".json", ".jsonl", ".ndjson"):
        return {"type": "files", "paths": [str(file)]}
    text = _read_text_file(str(file), svc.datasets.data_dir)
    if suffix in (".csv", ".tsv"):
        try:
            dialect: Any = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        return {"type": "csv", "path": str(file), "columns": columns_of(next(csv.reader(io.StringIO(text), dialect), []))}
    try:
        rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines()[:1]]
    except ValueError:
        rows = []
    if not rows or not isinstance(rows[0], dict) or detect_kind(rows[0]):
        return {"type": "jsonl", "path": str(file)}
    columns = columns_of(list(rows[0]))
    rows = rows if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    return {"rows": [{to: str(row.get(name) or "") for to, name in columns.items()} for row in rows if isinstance(row, dict)], "label": file.name}


def free_name(store: Any, wanted: str) -> str:
    """A name the studio takes: what it does not allow becomes a space, and a taken one gets a number."""
    name = re.sub(r"\s+", " ", re.sub(r"[^\w .\-]+", " ", wanted or "", flags=re.UNICODE)).strip(" .-_")[:70].strip(" .-_") or "Conjunto"
    taken = {d["name"] for d in store.datasets()}
    out, n = name, 2
    while out in taken:
        out, n = f"{name} {n}", n + 1
    return out


def dataset_from_file(svc: Any, path: str, title: str = "") -> dict[str, Any]:
    name = free_name(svc.store, title or Path(paths.clean_user_path(path)).stem)
    source = source_of(svc, path)
    if "rows" in source:
        records = [with_meta(row, source=source["label"]) for row in source["rows"]]
        spec = {"name": name, "sources": [{"type": "file", "label": source["label"]}]}
        return svc.datasets.import_records(records, spec, {"build": spec}, kind_of(source["rows"][0]))
    return svc.datasets.build({"name": name, "sources": [source]})


# ---- what it has --------------------------------------------------------------------------------------------------

def _dataset_thing(d: dict[str, Any]) -> dict[str, Any]:
    v = d["latest"]
    summary = f"{_n(v['records'])} ejemplos, {_n(v['tokens'])} tokens" + (f", {_n(v['pending'])} por revisar" if v["pending"] else "")
    return fm.thing("dataset", d["id"], d["name"], updated=v["created_ts"], created=d["created_ts"], revision=v["id"], summary=summary)


def _gguf(art: dict[str, Any]) -> Optional[Path]:
    path = Path(art["path"]) if art.get("path") else None
    return path if path and path.suffix.lower() == ".gguf" and path.is_file() else None


def _model_thing(a: dict[str, Any]) -> dict[str, Any]:
    size = f", {a['size'] / 1e9:.1f} GB".replace(".", ",") if a.get("size") else ""
    return fm.thing("model", a["id"], a["name"], updated=a["created_ts"], created=a["created_ts"], revision=a["id"], summary=KINDS.get(a["kind"], a["kind"]) + size,
                    formats=["model/json", *(["model/gguf"] if _gguf(a) else [])])


def _flat(record: dict[str, Any]) -> dict[str, str]:
    """One example as a row: prompt and response, or its text."""
    if record.get("messages"):
        turns = record["messages"]
        answer = next((i for i in range(len(turns) - 1, -1, -1) if turns[i].get("role") == "assistant"), len(turns))
        before = [t for t in turns[:answer] if t.get("role") != "system"]
        asked = before[0].get("content") if len(before) == 1 else "\n\n".join(f"{t.get('role')}: {t.get('content')}" for t in before)
        return {"prompt": str(asked or ""), "response": str(turns[answer].get("content") or "") if answer < len(turns) else ""}
    if "text" in record:
        return {"text": str(record["text"])}
    asked = "\n\n".join(str(record[k]) for k in ("instruction", "input", "prompt") if record.get(k))
    return {"prompt": asked, "response": str(record.get("output") or record.get("response") or "")}


def _rows(svc: Any, dataset: str) -> tuple[list[str], list[list[str]]]:
    version = svc.store.find_version(dataset)
    rows = [_flat(strip_meta(rec)) for rec in svc.datasets.read_records(version) if status_of(rec) == "ok"]
    names = ["text"] if rows and all("text" in row for row in rows) else ["prompt", "response"]
    return names, [[row.get(n) or (row.get("text", "") if n == "prompt" else "") for n in names] for row in rows]


def _facts(pairs: list[tuple[str, str, Any]]) -> dict[str, Any]:
    return fm.facts([{"label": {"es": es, "en": en}, "value": str(value)} for es, en, value in pairs if value not in (None, "", 0, "0")])


def install(app: Any) -> None:
    svc = lambda: app.state.services  # noqa: E731

    def dataset(ident: str) -> Optional[dict[str, Any]]:
        if str(ident).startswith("dv_"):                       # the page of a version has the version's address
            row = svc().store.db.one("SELECT dataset_id FROM dataset_versions WHERE id = ?", (str(ident),))
            ident = row["dataset_id"] if row else ident
        return next((d for d in svc().datasets.list() if d["id"] == str(ident) and d["latest"]), None)

    def model(ident: str) -> Optional[dict[str, Any]]:
        row = svc().store.db.one("SELECT id FROM artifacts WHERE id = ?", (str(ident),))
        return svc().store.artifact(row["id"]) if row else None

    def things(query: Any) -> list[dict[str, Any]]:
        out = []
        if query.wants("dataset"):
            out += [_dataset_thing(d) for d in svc().datasets.list() if d["latest"]]
        if query.wants("model"):
            out += [_model_thing(a) for a in svc().store.artifacts() if a["kind"] in KINDS]
        return [t for t in out if str(t["id"]) == str(query.id)] if query.id else out

    def preview(ref: Any) -> Any:
        if ref.kind == "dataset":
            d = dataset(ref.id)
            if d is None:
                return None
            names, rows = _rows(svc(), d["id"])
            v = d["latest"]
            return [fm.table(names, rows[:50], total=len(rows)),
                    _facts([("Para aprender", "To learn from", _n(v["train"])), ("Para examinar", "To test on", _n(v["eval"])), ("Por revisar", "To review", _n(v["pending"])), ("Tokens", "Tokens", _n(v["tokens"]))])]
        a = model(ref.id) if ref.kind == "model" else None
        if a is None:
            return None
        card = svc().lineage.card(a)
        parents = [p["name"] for p in (model(i) for i in a["parents"]) if p]
        loss = card["eval_loss"] if card["eval_loss"] is not None else card["final_loss"]
        return [_facts([("Tipo", "Type", KINDS.get(a["kind"], a["kind"])), ("Sale de", "Made from", ", ".join(parents)), ("Tamaño", "Size", f"{a['size'] / 1e9:.1f} GB".replace(".", ",") if a["size"] else ""),
                        ("Pérdida", "Loss", f"{loss:.3f}".replace(".", ",") if isinstance(loss, (int, float)) else ""), ("Veredicto", "Verdict", card["verdict"]), ("Notas", "Notes", str(a["notes"] or "")[:200])])]

    def material(ref: Any, type_: str) -> Any:
        if ref.kind == "dataset":
            d = dataset(ref.id)
            if d is None:
                return None
            names, rows = _rows(svc(), d["id"])
            if type_ == "table/json":
                return fm.content(json.dumps([dict(zip(names, row)) for row in rows], ensure_ascii=False, indent=1), type_)
            out = io.StringIO()
            csv.writer(out, lineterminator="\n").writerows([names, *rows])
            return fm.content(out.getvalue(), type_)
        a = model(ref.id) if ref.kind == "model" else None
        if a is None:
            return None
        if type_ == "model/gguf":
            path = _gguf(a)
            return path and fm.file(str(path), type_)
        return fm.content(json.dumps(svc().lineage.recipe(a["id"]), ensure_ascii=False, indent=1, default=str), type_)

    fm.install_fastapi(app, "pygmalion", things=things, preview=preview, material=material)
