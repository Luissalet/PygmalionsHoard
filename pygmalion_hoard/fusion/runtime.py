"""One ASGI process with explicit, independently owned module lifetimes.

Catalog discovery never imports an engine. A disabled module has no database
connection, worker, collector, watcher or listening socket.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import os
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool, ValidationError
from pygmalion_hoard.hoard_link.atomic import write_json_atomic

from pygmalion_hoard.hoard_link.where import hub_url


def under_way(module):
    """Whether a module that is on has something queued or running."""
    try:
        store = module.app.state.services.store
        if module.spec["id"] == "training":
            from pygmalion_hoard.store import ACTIVE_STATES
            return bool(store.jobs(states=list(ACTIVE_STATES), limit=1))
        return store.db.one("SELECT 1 FROM runs WHERE state IN ('queued', 'waiting_gpu', 'waiting_server', 'running') LIMIT 1") is not None
    except Exception:  # noqa: BLE001 - which page opens first is never a reason to fail
        return False


class Toggle(BaseModel):
    enabled: StrictBool


class Module:
    def __init__(self, spec, data_dir, factory):
        self.spec = spec
        self.data_dir = Path(data_dir)
        self.factory = factory
        self.app = None
        self.stack = None
        self.lock = asyncio.Lock()
        self.error = ""
        self.requests = {}
        self.stopping = False
        self.desired = False
        self.revision = 0
        self.native_condition = threading.Condition()
        self.native_active = 0
        self.cleanup_pending = False

    def native_call(self, name, arguments):
        from pygmalion_hoard.errors import PygmalionError
        from galton_hoard.agent_tools import call_tool
        from galton_hoard.errors import GaltonError
        from galton_hoard.hoard_link.agentkit import uncapped
        with self.native_condition:
            if self.app is None or self.stopping or self.cleanup_pending:
                raise PygmalionError("galton_unavailable", "galton_refused", tool=name, detail="Activa Evaluación en Funciones.")
            self.native_active += 1
            svc = self.app.state.services
        try:
            try:
                with uncapped():               # code reads this answer, not an assistant: a shortened list would be taken for the whole
                    return call_tool(svc, name, arguments, caller="pygmalion")
            except (GaltonError, ValidationError) as exc:
                raise PygmalionError("galton_unavailable", "galton_refused", tool=name, detail=str(exc)) from exc
        finally:
            with self.native_condition:
                self.native_active -= 1
                self.native_condition.notify_all()

    def drain_native(self):
        with self.native_condition:
            self.native_condition.wait_for(lambda: self.native_active == 0)

    def status(self):
        return {**self.spec, "enabled": self.app is not None,
                "data_dir": str(self.data_dir), "error": self.error}

    async def set_enabled(self, enabled, revision=None):
        async with self.lock:
            if revision is not None and revision != self.revision:
                return self.status()
            if enabled == (self.app is not None):
                return self.status()
            self.error = ""
            if enabled:
                stack = AsyncExitStack()
                try:
                    app = await asyncio.to_thread(self.factory, self.spec["id"], self.data_dir)
                    await stack.enter_async_context(app.router.lifespan_context(app))
                except Exception as exc:
                    await stack.aclose()
                    self.error = f"{type(exc).__name__}: {exc}"
                    raise
                self.app, self.stack = app, stack
            else:
                # Close before reporting OFF; calls share this lock and cannot
                # resume or queue new work while shutdown is in progress.
                self.stopping = True
                try:
                    pending = list(self.requests)
                    for task in pending:
                        if self.requests.get(task):
                            task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    await asyncio.to_thread(self.drain_native)
                    if self.cleanup_pending and hasattr(self.app.state, "services"):
                        await asyncio.to_thread(self.app.state.services.stop)
                    await self.stack.aclose()
                except Exception as exc:
                    self.cleanup_pending = True
                    self.error = "Shutdown pending: " + str(exc)
                    raise
                finally:
                    self.stopping = False
                self.app = self.stack = None
                self.cleanup_pending = False
            return self.status()

    async def request(self, method, path, **kwargs):
        async with self.lock:
            if self.app is None or self.stopping or self.cleanup_pending:
                raise HTTPException(409, detail={"error": "module_disabled", "module": self.spec["id"]})
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                return await client.request(method, path, **kwargs)


def read_choices(path):
    """Which modules are on and where each one keeps its data. A power cut can leave this file empty: then its twin is read,
    and without one the app opens with everything off instead of not opening."""
    for one in (path, path.with_name("modules.last.json")):
        try:
            saved = json.loads(one.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(saved, dict):
            return saved
    if path.exists():
        path.replace(path.with_name("modules.broken.json"))
    return {}


def keep_choices(path, payload):
    write_json_atomic(path, payload)
    write_json_atomic(path.with_name("modules.last.json"), payload)


def create_runtime(*, name, product, root, data_dir, specs, factory, port):
    root, data_dir = Path(root), Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    token_path = data_dir / "mcp-token"
    if not token_path.exists():
        token_path.write_text(secrets.token_hex(32), encoding="utf-8")
    token = token_path.read_text(encoding="utf-8").strip()
    settings_path = data_dir / "modules.json"
    saved = read_choices(settings_path)
    if saved:
        keep_choices(settings_path, saved)
    paths = saved.get("data_paths", {})
    paths.setdefault("training", str(data_dir))
    paths.setdefault("evaluation", str(data_dir / "evaluation"))
    modules = {s["id"]: Module(s, paths.get(s["id"], data_dir / s["id"]), factory) for s in specs}
    for key, module in modules.items():
        module.desired = key in saved.get("enabled", [])
    catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    by_name = {t["name"]: t for t in catalog}
    from galton_hoard.agent_instructions import AGENT_INSTRUCTIONS
    alias_instructions = AGENT_INSTRUCTIONS
    alias_link_health = {
        "name": "galton_link_health",
        "description": "Comprueba el enlace con Galton. / Check the Galton link.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "idempotentHint": True,
                        "destructiveHint": False, "openWorldHint": False},
    }
    alias_tools = [
        dict({key: value for key, value in row.items() if key not in ("module", "native_name")},
             name=row.get("native_name", row["name"]))
        for row in catalog if row.get("module") == "evaluation"
    ]

    from .native import configure_modules
    configure_modules(modules, port)

    def persist():
        payload = {"enabled": [k for k, m in modules.items() if m.desired], "data_paths": paths}
        keep_choices(settings_path, payload)

    @asynccontextmanager
    async def lifespan(app):
        try:
            for key in saved.get("enabled", []):
                if key in modules:
                    try:
                        await modules[key].set_enabled(True)
                    except Exception:
                        pass  # The dashboard displays the module's error; others remain usable.
            yield
        finally:
            for module in reversed(list(modules.values())):
                if module.app is not None:
                    await module.set_enabled(False)

    app = FastAPI(title=name, lifespan=lifespan)
    @app.exception_handler(ValidationError)
    async def invalid_arguments(request, exc):
        return JSONResponse({"error": "Invalid arguments", "code": "invalid_arguments"}, status_code=400)

    app.state.modules = modules
    app.state.token = token
    app.state.data_dir = data_dir

    @app.middleware("http")
    async def local_request_guard(request, call_next):
        # Reuse the family's established host/origin protection.
        from .native import check_request
        verdict = check_request(request.method, dict(request.headers), port, (), strict_ports=True)
        if verdict:
            return JSONResponse({"error": verdict[1]}, status_code=verdict[0])
        path = "/" + "/".join(part for part in request.url.path.casefold().split("/") if part)
        if request.method == "GET" and path == "/evaluation/api/agent/tools":
            return JSONResponse({"app": "galton", "tools": [*alias_tools, alias_link_health],
                                 "instructions": alias_instructions})
        if request.method == "POST" and path == "/evaluation/api/agent/" + alias_link_health["name"]:
            return JSONResponse({"error": "Unknown tool route"}, status_code=404)
        if request.method == "POST" and path in ("/evaluation/api/agent/call", "/evaluation/api/ui/call"):
            try:
                body = await request.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and alias_link_health["name"] in (body.get("name"), body.get("tool")):
                if path != "/evaluation/api/agent/call":
                    return JSONResponse({"error": "Unknown tool route"}, status_code=404)
                auth = request.headers.get("authorization", "")
                if not auth.isascii() or not secrets.compare_digest(auth, "Bearer " + token):
                    return JSONResponse({"error": "Invalid token"}, status_code=401)
                if (any(body.get(key, alias_link_health["name"]) != alias_link_health["name"] for key in ("name", "tool"))
                        or any(body.get(key, {}) != {} for key in ("arguments", "args"))):
                    return JSONResponse({"error": "Invalid arguments"}, status_code=400)
                return JSONResponse({"ok": True, "app": "galton", "status": "ready"})
        if request.url.path in ("/api/copilot/info", "/api/copilot/proxy"):
            # The shared launcher uses root URLs. Keep each native page's
            # historical assistant namespace and saved conversation space.
            try:
                referer = urlsplit(request.headers.get("referer", ""))
            except ValueError:
                referer = None
            if referer is not None and (referer.scheme, referer.netloc.lower()) == (request.url.scheme, request.url.netloc.lower()):
                key = referer.path.split("/", 2)[1] if referer.path.startswith("/") else ""
                if key in ("training", "evaluation") and referer.path.startswith("/" + key + "/"):
                    from .native_response import NativeResponse
                    return NativeResponse(modules[key], request.url.path.lstrip("/"), name=name, product=product, on_quit=persist)
        return await call_next(request)

    def authorize(request):
        auth = request.headers.get("authorization", "")
        if not secrets.compare_digest(auth, "Bearer " + token):
            raise HTTPException(401, "Invalid token")

    def module_for(key):
        if key not in modules:
            raise HTTPException(404, "Unknown module")
        return modules[key]

    def working():
        """A job queued or running in either half: the Hub does not close the app meanwhile."""
        training, evaluation = modules["training"].app, modules["evaluation"].app
        if training is not None:
            jobs = training.state.services.jobs
            if jobs.enabled and any(lane["queued"] or lane["current"] for lane in jobs.status()["lanes"].values()):
                return True
        return evaluation is not None and bool(evaluation.state.services.store.runs(states=("queued", "waiting_gpu", "running"), limit=1))

    @app.get("/api/health")
    async def health():
        return {**({"busy": True} if await asyncio.to_thread(working) else {}),
                "service": product + "-hoard", "name": name, "version": "1.0.0", "status": "healthy",
                "modules": [m.status() for m in modules.values()],
                "dataDirConfigured": True, "offline": os.environ.get("PYGMALION_OFFLINE") == "1",
                "hoard_link": {}, "counts": {},
                "scheduler": modules["training"].app.state.services.jobs.alive() if modules["training"].app else False}

    async def running_hub() -> str:
        """The address of the Hub when it is there, for the link of the side bar; "" without one."""
        url = hub_url()
        try:
            async with httpx.AsyncClient(timeout=0.5) as client:
                return url if (await client.get(url + "/api/health")).is_success else ""
        except httpx.HTTPError:
            return ""

    @app.get("/api/modules")
    async def module_list():
        return {"name": name, "modules": [m.status() for m in modules.values()], "hub": await running_hub()}

    @app.put("/api/modules/{key}")
    async def toggle_module(key: str, body: Toggle):
        module = module_for(key)
        module.revision += 1
        revision = module.revision
        module.desired = body.enabled
        persist()
        try:
            result = await module.set_enabled(body.enabled, revision)
        except Exception as exc:
            if module.revision == revision:
                module.desired = False
            persist()
            raise HTTPException(503, f"No se pudo activar el modulo: {exc}") from exc
        persist()
        return result

    @app.post("/api/modules/stop-all")
    async def stop_all():
        requests = []
        for module in modules.values():
            module.revision += 1
            module.desired = False
            requests.append((module, module.revision))
        persist()
        for module, revision in requests:
            await module.set_enabled(False, revision)
        persist()
        return await module_list()

    from .link_health import link_health_definition

    link_health = link_health_definition()
    controls = [
        link_health,
        {"name": product + "_modules", "description": "List modules, their enabled state and data locations. Does not start engines.",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": product + "_set_module", "description": "Explicitly enable or disable one module. All modules default OFF. Enable only when the user requests this function.",
         "inputSchema": {"type": "object", "properties": {"module": {"type": "string", "enum": list(modules)}, "enabled": {"type": "boolean"}}, "required": ["module", "enabled"]}},
    ]

    @app.get("/api/agent/tools")
    async def tools():
        return {"service": product + "-hoard", "tools": controls + [{k: v for k, v in t.items() if k not in ("module", "native_name")} for t in catalog],
                "instructions": "Independent modules, all OFF on first use. Never enable a collector merely to discover its tools. Existing tool names and schemas are preserved."}

    @app.post("/api/agent/call")
    async def call(request: Request):
        authorize(request)
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(400, "Invalid JSON")
        return await dispatch(payload)

    async def dispatch(payload):
        if not isinstance(payload, dict):
            raise HTTPException(400, "Expected an object")
        tool, args = payload.get("name"), payload.get("arguments") or {}
        if not isinstance(tool, str) or not isinstance(args, dict):
            raise HTTPException(400, "Expected a tool name and arguments object")
        if tool == link_health["name"]:
            if payload.get("arguments") not in (None, {}):
                raise HTTPException(400, "Link health takes no arguments.")
            return {"ok": True, "app": product, "status": "ready"}
        if tool == product + "_modules":
            return await module_list()
        if tool == product + "_set_module":
            return await toggle_module(args.get("module"), Toggle(enabled=args.get("enabled")))
        if tool not in by_name:
            raise HTTPException(404, "Unknown tool")
        module = modules[by_name[tool]["module"]]
        if tool == "dataset_from_file" and module.app is None:  # a file sent here is a request to open the training side
            await toggle_module(by_name[tool]["module"], Toggle(enabled=True))
        module_token_file = module.data_dir / "mcp-token"
        module_token = module_token_file.read_text(encoding="utf-8").strip() if module_token_file.exists() else ""
        response = await module.request("POST", "/api/agent/call", json={**payload, "name": by_name[tool].get("native_name", tool)},
                                        headers={"Host": f"127.0.0.1:{port}", "Authorization": "Bearer " + module_token})
        return JSONResponse(response.json(), status_code=response.status_code)

    @app.api_route("/capture/{path:path}", methods=["GET", "POST", "OPTIONS"])
    async def capture_alias(path: str):
        from .native_response import NativeResponse
        return NativeResponse(modules["training"], "capture/" + path, name=name, product=product, on_quit=persist)
    @app.get("/")
    async def index():
        """The work comes first: training, or evaluation when training is off or only evaluation has something under way. The
        page of the modules opens here only when both are off."""
        on = [key for key in ("training", "evaluation") if modules[key].app is not None]
        if not on:
            return FileResponse(root / "web" / "index.html")
        busy = [key for key in on if await asyncio.to_thread(under_way, modules[key])]
        return RedirectResponse(f"/{(busy or on)[0]}/", status_code=307)

    @app.get("/functions")
    async def functions():
        return FileResponse(root / "web" / "index.html")

    from .family import install_family
    install_family(app, modules)

    # The family looks for an app's things at its root; here they belong to the training module.
    from ..hoard_link import fam_gestures, fam_materials
    fam_gestures.install_fastapi(app, app_id=product, name=name, root=root.parent)

    async def family_things(request: Request):
        from .native_response import NativeResponse
        return NativeResponse(module_for("training"), request.url.path.lstrip("/"), name=name, product=product, on_quit=persist)
    for family_path in (fam_materials.THINGS_PATH, fam_materials.PREVIEW_PATH, fam_materials.ASSET_PATH, fam_materials.MATERIAL_PATH):
        app.add_api_route(family_path, family_things, methods=["GET"], include_in_schema=False)

    from .native import install_copilot
    install_copilot(app, product, str(data_dir), app_name=name, inject=False)

    app.mount("/static", StaticFiles(directory=root / "web"), name="static")

    @app.api_route("/{key}/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
    async def module_route(key: str, path: str, request: Request):
        module = module_for(key)
        if module.app is None and not path.startswith("api/"):
            return RedirectResponse("/functions#" + key, status_code=303)
        from .native_response import NativeResponse
        return NativeResponse(module, path, name=name, product=product, on_quit=persist)

    from ..hoard_link.fast import install as install_shrink
    install_shrink(app)                 # text goes compressed to a phone
    return app
