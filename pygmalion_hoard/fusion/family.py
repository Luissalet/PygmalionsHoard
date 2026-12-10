"""Read-only family surfaces for the unified studio."""
import json
import re

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from pygmalion_hoard.hoard_link import fam_open, fam_related
from pygmalion_hoard.hoard_link.related_element import RELATED_JS


def install_family(app, modules):
    fam_open.install_fastapi(app)

    @app.get(fam_related.SCRIPT_PATH, include_in_schema=False)
    async def related_script():
        return Response(RELATED_JS, media_type="application/javascript", headers={"Cache-Control": "no-cache"})

    @app.get(fam_related.RELATED_PATH, include_in_schema=False)
    async def related(request: Request):
        uri = request.query_params.get("uri", "")
        item = fam_open.parse(uri)
        title = await _title(item, modules) if item else None
        if title:
            answer = await run_in_threadpool(fam_related.related, uri=item["uri"], title=title,
                                            exclude_app=("pygmalion", "galton"), limit=6, timeout_s=4.0)
        else:
            answer = fam_related.declined()
        return JSONResponse(answer, headers={"Cache-Control": "no-store"})


async def _title(item, modules):
    """Use a stored identity, never query parameters, notes, or benchmark content."""
    owner, kind, record_id = item["app"], item["kind"], item["id"]
    if not record_id or "/" in record_id or item["locator"]:
        return None
    if (owner, kind) == ("pygmalion", "model"):
        module = modules["training"]
    elif owner == "galton" and kind in ("model", "suite"):
        module = modules["evaluation"]
    else:
        return None
    async with module.lock:
        if module.app is None or module.stopping or module.cleanup_pending:
            return None
        store = module.app.state.services.store
        if owner == "pygmalion":
            # Only upstream model identifiers are shareable, not local names or model paths.
            row = store.db.one("SELECT name, recipe FROM artifacts WHERE id = ? AND kind = 'base'", (record_id,))
            if not row:
                return None
            recipe = json.loads(row["recipe"])
            name = recipe.get("repo_id") or row["name"]
            return name if re.fullmatch(r"[\w.-]+/[\w.-]+", name, re.ASCII) else None
        if kind == "suite":
            suite = store.find_suite(record_id)
            return suite["name"] if suite and suite["id"] == record_id and suite["builtin"] else None
        row = store.db.one("SELECT name, meta FROM contestants WHERE id = ? AND enabled = 1", (record_id,))
        if row:
            meta = json.loads(row["meta"] or "{}")
            if not (meta.get("private") or meta.get("archived")):
                return row["name"]
    return None
