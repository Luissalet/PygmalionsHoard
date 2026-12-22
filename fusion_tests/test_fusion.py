import asyncio
import importlib.util
import json
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from pygmalion_hoard.fusion.app import create_app
from pygmalion_hoard.fusion.runtime import Module

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def app(tmp_path, monkeypatch):
    for prefix in ('PYGMALION_', 'GALTON_', 'HOARD_', 'FAUSTUS_', 'HF_', 'OLLAMA_'):
        import os
        for name in list(os.environ):
            if name.startswith(prefix): monkeypatch.delenv(name)
    for name, value in {'PYGMALION_OFFLINE':'1','PYGMALION_SCHEDULER':'0','GALTON_OFFLINE':'1','GALTON_FAKE':'1','GALTON_SCHEDULER':'0','HOARD_HUB_AUTOSTART':'0'}.items():
        monkeypatch.setenv(name,value)
    return create_app(data_dir=tmp_path / 'data', port=5202)

@pytest.fixture
def client(app):
    with TestClient(app, base_url='http://127.0.0.1:5202') as client:
        client.headers.update({'Authorization':'Bearer '+app.state.token})
        yield client

def switch(client, module, enabled=True):
    response=client.put('/api/modules/'+module,json={'enabled':enabled})
    assert response.status_code == 200,response.text
    return response.json()

def call(client, name, arguments=None):
    return client.post('/api/agent/call',json={'name':name,'arguments':arguments or {}})

def test_catalog_complete_and_static_without_engines(client, app):
    from pygmalion_hoard.agent_tools import tool_catalog as training
    from galton_hoard.agent_tools import tool_catalog as evaluation
    tools=client.get('/api/agent/tools').json()['tools']
    training_names = {t['name'] for t in training()}
    evaluation_names = [
        'evaluation_' + t['name'] if t['name'] in training_names else t['name']
        for t in evaluation()
    ]
    expected = [*training_names, *evaluation_names, 'pygmalion_modules', 'pygmalion_set_module', 'pygmalion_link_health']
    assert sorted(t['name'] for t in tools) == sorted(expected)
    by_name={t['name']:t for t in tools}
    for original in training(): assert by_name[original['name']]==original
    for original in evaluation():
        name=original['name']
        if name in training_names:name='evaluation_'+name
        assert by_name[name]=={**original,'name':name}
    assert all(m.app is None for m in app.state.modules.values())
    assert not list(app.state.data_dir.rglob('*.db'))
    assert call(client,'galton_overview').status_code==409
    assert call(client,'settings_get').status_code==409
    assert not list(app.state.data_dir.rglob('*.db'))
    assert client.get('/').status_code==200

def test_link_health_leaves_training_and_evaluation_off(tmp_path, monkeypatch):
    from mcp_server import catalog
    from pygmalion_hoard.fusion import native
    from pygmalion_hoard.hoard_link import family

    def forbidden(*args, **kwargs):
        raise AssertionError("Probe started an engine or emitted an event")

    monkeypatch.setattr(native, "factory", forbidden)
    monkeypatch.setattr(family, "record_call", forbidden)
    app = create_app(data_dir=tmp_path, port=5202)
    with TestClient(app, base_url="http://127.0.0.1:5202") as client:
        tools = client.get("/api/agent/tools").json()["tools"]
        probe = next(row for row in tools if row["name"] == "pygmalion_link_health")
        assert probe["annotations"]["readOnlyHint"] is True
        assert not probe["inputSchema"].get("required")
        assert next(row for row in catalog() if row["name"] == probe["name"]) == probe
        body = {"name": probe["name"], "arguments": {}}
        headers = {"Authorization": "Bearer " + app.state.token}
        assert client.post("/api/agent/call", json=body).status_code == 401
        result = client.post("/api/agent/call", json=body, headers=headers)
        assert result.status_code == 200
        assert result.json() == {"ok": True, "app": "pygmalion", "status": "ready"}
        for path in ("/api/agent/call/", "/api/agent/CALL", "/api/agent/CALL/"):
            assert client.post(path, json=body, headers=headers).status_code == 404
        assert all(module.app is None for module in app.state.modules.values())
        assert not list(tmp_path.rglob("*.db"))


def test_training_and_evaluation_independent_native_bridge(client, app):
    switch(client,'training')
    assert call(client,'settings_get').status_code==200
    assert call(client,'galton_overview').status_code==409
    assert client.get('/training/').status_code==200
    train=app.state.modules['training'].app.state.services
    assert train.galton.available()=={'ok':False,'via':'native','detail':''}
    switch(client,'evaluation')
    evaluate=app.state.modules['evaluation'].app.state.services
    assert evaluate.scheduler.paused()
    assert not evaluate.config.resume_pending
    assert train.config.defer_existing_jobs
    assert train.galton.call('suites_list',{})==call(client,'suites_list').json()
    assert call(client,'evaluation_settings_get').status_code==200
    assert client.get('/evaluation/').status_code==200
    assert client.get('/evaluation/api/dashboard').status_code==200
    assert client.get('/training/api/dashboard').status_code==200
    switch(client,'automation')
    assert not evaluate.scheduler.paused()
    switch(client,'automation',False)
    assert evaluate.scheduler.paused()
    switch(client,'evaluation',False)
    assert not train.galton.available()['ok']
    assert call(client,'settings_get').status_code==200
    with pytest.raises(Exception,match='Activa|refused|Galton'): train.galton.call('suites_list',{})
    switch(client,'training',False)
    assert not any(m.app is not None for m in app.state.modules.values())

def test_memory_search_import_and_publish_metadata(client, monkeypatch):
    from pygmalion_hoard.hoard_link import fam_know

    uri = "hoard://example/document/synthetic"
    monkeypatch.setattr(fam_know, "recall", lambda query, **kwargs: {
        "ok": True, "result": {"hits": [{"uri": uri, "title": "Synthetic arithmetic", "snippet": "The example score is ten."}]}
    })
    sent = []
    def remember(item, **kwargs):
        sent.append(item)
        return {"ok": True}
    monkeypatch.setattr(fam_know, "remember", remember)
    switch(client, "training")
    hit, = call(client, "dataset_memory_search", {"query": "arithmetic"}).json()["items"]
    response = call(client, "dataset_create", {"name": "Synthetic memory", "sources": [
        {"type": "jsonl", "label": hit["uri"], "text": json.dumps({"text": hit["snippet"]})}
    ]})
    assert response.status_code == 200
    version = response.json()["result"]["version"]["id"]
    result = call(client, "dataset_publish", {"dataset": version}).json()
    assert result["ok"] and result["uri"].endswith(version)
    entry, = sent
    assert entry["kind"] == "dataset" and entry["uri"] == result["uri"]
    assert entry["meta"]["records"] == 1
    assert hit["snippet"] not in json.dumps(entry)
    assert call(client, "dataset_records", {"dataset": version}).json()["records"][0]["source"] == uri


def test_export_partitions_can_be_reimported(client):
    switch(client, "training")
    rows = [{"prompt": f"Add one to {i}", "response": str(i + 1)} for i in range(10)]
    created = call(client, "dataset_create", {
        "name": "Synthetic sums",
        "sources": [{"type": "jsonl", "text": "\n".join(map(json.dumps, rows))}],
        "split": {"eval_pct": 20, "min_eval": 2},
    })
    assert created.status_code == 200
    train, held = [call(client, "dataset_export", {"dataset": "Synthetic sums", "split": split}).json()
                   for split in ("train", "eval")]
    assert train["count"] == 8 and held["count"] == 2
    assert {json.loads(line)["prompt"] for line in (train["jsonl"] + held["jsonl"]).splitlines()} == {
        record["prompt"] for record in rows
    }
    page = call(client, "dataset_export", {"dataset": held["version"], "split": "eval", "limit": 1}).json()
    assert page["next_offset"] == 1 and page["count"] == 1
    imported = call(client, "dataset_create", {"name": "Synthetic held-out",
                                               "sources": [{"type": "jsonl", "text": held["jsonl"]}]}).json()
    assert imported["result"]["version"]["kind"] == "instruction"
    assert imported["result"]["version"]["records"] == 2


def test_build_suite_from_exact_held_out_version(client, app):
    switch(client, "training")
    switch(client, "evaluation")
    created = call(client, "dataset_create", {
        "name": "Synthetic sums",
        "sources": [{"type": "jsonl", "text": "\n".join(
            json.dumps({"prompt": f"Add one to {i}", "response": str(i + 1)}) for i in range(10)
        )}],
        "split": {"eval_pct": 20, "min_eval": 2},
    })
    assert created.status_code == 200
    dataset, = call(client, "datasets_list").json()["datasets"]
    assert dataset["latest"]["eval"] == 2
    version = dataset["latest"]["id"]
    response = call(client, "dataset_build_suite", {"dataset": version})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["suite"]["created"] and result["suite"]["cases"] == 2
    assert result["source"] == f"hoard://pygmalion/dataset-version/{version}"
    detail = call(client, "suite_get", {"suite": result["suite"]["id"]}).json()["suite"]
    assert result["source"] in detail["description"]
    repeated = call(client, "dataset_build_suite", {"dataset": version}).json()["suite"]
    assert not repeated["created"] and repeated["id"] == result["suite"]["id"]
    assert call(client, "dataset_get", {"dataset": version, "include_dataset": True}).json()["dataset"]["id"] == dataset["id"]


def test_a_page_the_evaluation_module_marks_as_content_goes_through_the_shell_untouched(client, app, tmp_path):
    switch(client,'evaluation')
    ev=app.state.modules['evaluation'].app.state.services
    folder=tmp_path/'page';folder.mkdir()
    (folder/'index.html').write_text('<!doctype html><html><head><title>Mine</title></head><body><h1>animation</h1></body></html>',encoding='utf-8')
    run=ev.video_store.create_run(label='t',state='done',model='m',jury='m',prompts=['p'],settings={},progress={},total=3,source='test')
    ev.video_store.upsert_item(run['id'],'p',state='done',outcome='done',folder=str(folder))
    screen=client.get('/evaluation/')
    assert screen.status_code==200 and 'shell-bar' in screen.text
    page=client.get(f"/evaluation/api/videobench/{run['id']}/p/play.html")
    assert page.status_code==200 and '<title>Mine</title>' in page.text and 'shell-bar' not in page.text and '/static/module-shell.css' not in page.text
    assert 'x-hoard-raw' not in page.headers and 'sandbox' in page.headers['content-security-policy']
    switch(client,'evaluation',False)

def test_data_mapping_in_place_and_off_persisted(tmp_path, monkeypatch):
    data=tmp_path/'merged';training=tmp_path/'original-training';evaluation=tmp_path/'original-evaluation'
    data.mkdir();training.mkdir();evaluation.mkdir()
    (training/'sentinel.bin').write_bytes(b'train');(evaluation/'sentinel.bin').write_bytes(b'eval')
    settings={'data_paths':{'training':str(training),'evaluation':str(evaluation)},'enabled':[]}
    (data/'modules.json').write_text(json.dumps(settings))
    app=create_app(data_dir=data,port=5202)
    with TestClient(app,base_url='http://127.0.0.1:5202') as client:
        result=client.post('/api/modules/stop-all')
        assert result.status_code==200
    assert (training/'sentinel.bin').read_bytes()==b'train'
    assert (evaluation/'sentinel.bin').read_bytes()==b'eval'
    assert json.loads((data/'modules.json').read_text())['enabled']==[]
    assert list(training.iterdir())==[training/'sentinel.bin']
    assert list(evaluation.iterdir())==[evaluation/'sentinel.bin']

@pytest.mark.asyncio
async def test_stopping_drains_native_calls_before_database_close(monkeypatch,tmp_path):
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    from galton_hoard import agent_tools
    entered=threading.Event();release=threading.Event();closed=[]
    @asynccontextmanager
    async def lifespan(app):
        app.state.services=object()
        yield
        assert release.is_set();closed.append(True)
    native=FastAPI(lifespan=lifespan)
    module=Module({'id':'evaluation'},tmp_path,lambda *args:native)
    def slow(*args,**kwargs):entered.set();release.wait(3);return {'ok':True}
    monkeypatch.setattr(agent_tools,'call_tool',slow)
    await module.set_enabled(True)
    thread=threading.Thread(target=lambda:module.native_call('slow',{}));thread.start()
    assert await asyncio.to_thread(entered.wait,1)
    stopping=asyncio.create_task(module.set_enabled(False));await asyncio.sleep(.05)
    assert module.stopping and not stopping.done() and not closed
    with pytest.raises(Exception):module.native_call('new',{})
    release.set();await stopping;thread.join()
    assert closed==[True] and module.app is None

def test_stdio_catalog_has_no_engine_import_side_effects(tmp_path):
    import subprocess,sys,os
    code = '''
import json, mcp_server, sys
print(json.dumps([tool["name"] for tool in mcp_server.catalog()]))
assert "galton_hoard.services" not in sys.modules
assert "pygmalion_hoard.services" not in sys.modules
'''
    result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=30,env={**os.environ,'PYGMALION_DATA_DIR':str(tmp_path)})
    assert result.returncode==0,result.stderr
    native = json.loads((ROOT / 'pygmalion_hoard/fusion/catalog.json').read_text(encoding='utf-8'))
    expected = [*(tool['name'] for tool in native), 'pygmalion_modules', 'pygmalion_set_module', 'pygmalion_link_health']
    assert sorted(json.loads(result.stdout)) == sorted(expected)
    assert list(tmp_path.iterdir())==[]

@pytest.mark.asyncio
async def test_retry_pending_shutdown_keeps_database_open_until_workers_finish(tmp_path):
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    class Services:
        attempts=0
        closed=False
        def stop(self):
            self.attempts+=1
            if self.attempts==1:raise RuntimeError('worker still joining')
            self.closed=True
    svc=Services()
    @asynccontextmanager
    async def life(app):
        app.state.services=svc
        yield
        svc.stop()
    native=FastAPI(lifespan=life)
    module=Module({'id':'evaluation'},tmp_path,lambda *args:native)
    await module.set_enabled(True)
    with pytest.raises(RuntimeError):await module.set_enabled(False)
    assert module.app is native and module.cleanup_pending and not svc.closed
    await module.set_enabled(False)
    assert module.app is None and svc.closed and svc.attempts==2

def test_native_contract_clock_and_validation(client, app):
    switch(client,'training')
    bridge=app.state.modules['training'].app.state.services.galton
    assert isinstance(bridge.clock(),float)
    bridge.sleep(0)
    assert call(client,'pygmalion_set_module',{'module':'training','enabled':'yes'}).status_code==400
    assert client.post('/api/agent/call',json=[]).status_code==400
    assert client.post('/api/agent/call',content='{oops').status_code==400

def test_adoption_maps_original_data_without_opening_it(tmp_path):
    import subprocess,sys
    evaluation=tmp_path/'original';evaluation.mkdir()
    sentinel=evaluation/'galton.db';sentinel.write_bytes(b'not a real database')
    data=tmp_path/'merged'
    run=subprocess.run([sys.executable,str(ROOT/'scripts/adopt_evaluation.py'),'--data-dir',str(data),'--evaluation-data',str(evaluation)],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    settings=json.loads((data/'modules.json').read_text())
    assert settings['enabled']==[] and settings['data_paths']['evaluation']==str(evaluation.resolve())
    assert sentinel.read_bytes()==b'not a real database' and list(evaluation.iterdir())==[sentinel]

def test_all_historical_queued_jobs_wait_for_explicit_resume(client,app):
    switch(client,'training')
    svc=app.state.modules['training'].app.state.services
    with svc.db.tx():
        previous=[svc.store.create_job('convert','cpu',{}) for _ in range(2001)]
    svc.jobs.start()
    assert len(svc.jobs._held_jobs)==2001
    assert svc.store.next_queued('cpu',exclude_ids=svc.jobs._held_jobs) is None
    fresh=svc.store.create_job('convert','cpu',{})
    assert svc.store.next_queued('cpu',exclude_ids=svc.jobs._held_jobs)['id']==fresh['id']
    assert svc.jobs.view(previous[0])['resumable']
    resumed=svc.jobs.resume(previous[0]['id'])
    assert resumed['state']=='queued' and previous[0]['id'] not in svc.jobs._held_jobs

def test_training_evaluator_finishes_against_native_evaluation_engine(client,app):
    from evaluation_tests.helpers import add_gguf
    switch(client,'training');switch(client,'evaluation')
    training=app.state.modules['training'].app.state.services
    evaluation=app.state.modules['evaluation'].app.state.services
    add_gguf(evaluation,'fusion-parent',accuracy=.5,seed=1)
    add_gguf(evaluation,'fusion-child',accuracy=1)
    parent=training.store.create_artifact('ollama','fusion-parent',path='fusion-parent')
    child=training.store.create_artifact('ollama','fusion-child',path='fusion-child',parents=[parent['id']])
    result=training.evaluator.run(child['id'],against=parent['id'],intent='smoke',suites=['rapida'],regression=False,settings={'effort':'off'})
    assert result['run'] and result['contestants']['parent']!=result['contestants']['child']
    assert result['verdict'] in ('better','no_clear_difference')
    assert evaluation.store.run(result['run'])['state']=='done'
    assert evaluation.store.run(result['run'])['caller']=='pygmalion'
    assert training.store.artifact(child['id'])['metrics']['galton']['run']==result['run']
    assert evaluation.fake_world.calls


def test_native_errors_keep_the_training_evaluator_contract(client,app):
    from pygmalion_hoard.errors import PygmalionError
    switch(client,'training');switch(client,'evaluation')
    bridge=app.state.modules['training'].app.state.services.galton
    with pytest.raises(PygmalionError) as caught:bridge.call('model_get',{'model':'missing-native'})
    assert caught.value.code=='galton_unavailable' and 'missing-native' in caught.value.message

def test_the_shared_scripts_and_fonts_reach_each_module(client):
    import re
    for key in ('training','evaluation'):
        switch(client,key)
        shared=re.findall(r'src="([^"]*api/family/[^"]+)"',client.get('/'+key+'/').text)
        assert shared and len(shared)==len(set(shared)) and all(client.get(path).status_code==200 for path in shared)
        assert client.get('/api/family/fonts/radio-canada.woff2').status_code==200

def test_native_pwa_workers_and_caches_stay_inside_each_module(client):
    import re
    for key in ('training','evaluation'):
        switch(client,key)
        page=client.get('/'+key+'/')
        scripts=re.findall(r'<script[^>]+src="([^"]+)"',page.text)
        built=client.get(next(path for path in scripts if '/assets/' in path))
        assert built.status_code==200 and '"/'+key+'/sw.js"' in built.text
        manifest=client.get('/'+key+'/manifest.webmanifest').json()
        assert manifest['start_url']=='/'+key+'/' and manifest['scope']=='/'+key+'/'
        worker=client.get('/'+key+'/sw.js')
        assert worker.status_code==200 and worker.headers['service-worker-allowed']=='/'+key+'/'
        assert 'name.startsWith("'+key+'-")' in worker.text
        assert 'pathname.startsWith("/'+key+'/api/")' in worker.text
        # another machine (a phone) gets the same page, compressed once and by the shell
        phone=client.get('/'+key+'/',headers={'accept-encoding':'gzip','x-forwarded-for':'10.0.0.9'})
        assert phone.headers['content-encoding']=='gzip' and phone.text==page.text and '<body' in phone.text
        near=client.get('/'+key+'/',headers={'accept-encoding':'identity'})
        assert 'content-encoding' not in near.headers and near.text==page.text

@pytest.fixture
def fake_copilot(monkeypatch):
    requests=[]
    real_client=httpx.AsyncClient
    def respond(request):
        requests.append(request)
        if request.url.path=='/api/hoard-copilot/capabilities':
            return httpx.Response(200,json={'contract_version':'1.0'})
        if request.url.path=='/api/hoard-copilot/sessions':
            return httpx.Response(200,json=json.loads(request.content))
        raise AssertionError('Unexpected copilot request: '+str(request.url))
    def fake_client(*args,**kwargs):
        kwargs['transport']=httpx.MockTransport(respond)
        return real_client(*args,**kwargs)
    monkeypatch.setattr(httpx,'AsyncClient',fake_client)
    return requests


def test_native_copilot_preserves_ids_spaces_context_and_prefixed_routes(client,app,fake_copilot):
    original={}
    for key in ('training','evaluation'):
        module=app.state.modules[key]
        module.data_dir.mkdir(parents=True,exist_ok=True)
        space=module.data_dir/'copilot-space-id'
        if not space.exists():space.write_text('saved-'+key+'-space',encoding='utf-8')
        original[key]=space.read_text(encoding='utf-8')
        switch(client,key)
    infos={}
    for key,app_id in [('training','pygmalion'),('evaluation','galton')]:
        headers={'Referer':'http://127.0.0.1:5202/'+key+'/#/ajustes'}
        info=client.get('/api/copilot/info',headers=headers)
        assert info.status_code==200,info.text
        info=info.json();infos[key]=info
        assert info['app_id']==info['tool_server_id']==app_id
        assert info['data_space_id']==original[key]
        direct=client.get('/'+key+'/api/copilot/info',follow_redirects=False)
        assert direct.status_code==200 and direct.json()==info
        payload={'path':'/api/hoard-copilot/sessions','method':'POST','body':{'context':{'origin':{'page':'preserved'}},'hoard_context':{'origin':{'selection':'kept'}}}}
        for path,ref in [('/api/copilot/proxy',headers),('/'+key+'/api/copilot/proxy',{})]:
            result=client.post(path,json=payload,headers=ref,follow_redirects=False)
            assert result.status_code==200,result.text
            body=result.json()
            for field in ('context','hoard_context'):
                assert body[field]['origin']['app_id']==app_id
                assert body[field]['origin']['data_space_id']==original[key]
            assert body['context']['origin']['page']=='preserved'
            assert body['hoard_context']['origin']['selection']=='kept'
    assert infos['training']['data_space_id']!=infos['evaluation']['data_space_id']
    central=client.get('/api/copilot/info').json()
    assert central['app_id']==central['tool_server_id']=='pygmalion'
    assert central['data_space_id']==(app.state.data_dir/'copilot-space-id').read_text(encoding='utf-8')
    for referer in ('http://elsewhere.invalid:5202/evaluation/','http://127.0.0.1:5202/evaluation-other/','http://[invalid/evaluation/'):
        assert client.get('/api/copilot/info',headers={'Referer':referer}).json()==central
    assert fake_copilot


def test_disabled_copilot_does_not_open_native_history_or_start_engines(client,app,fake_copilot):
    def files():
        return {str(p.relative_to(app.state.data_dir)):p.read_bytes() for p in app.state.data_dir.rglob('*') if p.is_file()}
    before=files()
    for key in ('training','evaluation'):
        headers={'Referer':'http://127.0.0.1:5202/'+key+'/'}
        for path in ('/api/copilot/info','/'+key+'/api/copilot/info'):
            result=client.get(path,headers=headers,follow_redirects=False)
            assert result.status_code==409 and result.json()['error']=='module_disabled'
        for path in ('/api/copilot/proxy','/'+key+'/api/copilot/proxy'):
            result=client.post(path,headers=headers,json={'path':'/api/hoard-copilot/sessions'},follow_redirects=False)
            assert result.status_code==409
    assert not fake_copilot
    assert files()==before and not list(app.state.data_dir.rglob('*.db'))
    assert all(module.app is None for module in app.state.modules.values())
    assert client.get('/api/copilot/info').status_code==200
    assert files()==before


def test_galton_link_health_never_dispatches_to_module(tmp_path, monkeypatch):
    app = create_app(data_dir=tmp_path, port=5202)
    module = app.state.modules["evaluation"]

    async def forbidden(*args, **kwargs):
        raise AssertionError("A link probe reached the native module")

    from pygmalion_hoard.fusion.native_response import NativeResponse
    monkeypatch.setattr(NativeResponse, "__call__", forbidden)
    monkeypatch.setattr(module, "set_enabled", forbidden)
    with TestClient(app, base_url="http://127.0.0.1:5202") as client:
        files = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
        name = "galton_link_health"
        payload = {"name": name, "tool": name, "arguments": {}, "caller": "hub-link-check"}
        headers = {"Authorization": "Bearer " + app.state.token}
        prefix = "/evaluation/api/agent"
        catalogue = client.get(prefix + "/tools").json()
        assert catalogue["app"] == "galton" and catalogue["instructions"]
        tools = catalogue["tools"]
        assert [row["name"] for row in tools].count(name) == 1
        manifest_path = Path(__file__).resolve().parents[1] / "compatibility/galton/faustus-plugin.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["x-family"]["link_check"]["tools"] == [row["name"] for row in tools]
        probe = next(row for row in tools if row["name"] == name)
        assert probe["annotations"]["readOnlyHint"]
        assert probe["inputSchema"]["additionalProperties"] is False
        assert name not in {row["name"] for row in client.get("/api/agent/tools").json()["tools"]}
        for url in (prefix + "/call", prefix + "/call/", prefix.upper() + "/CALL",
                    prefix.replace("/api", "//api") + "/call", prefix + "/call?probe=1"):
            response = client.post(url, json=payload, headers=headers)
            assert response.status_code == 200
            assert response.json() == {"ok": True, "app": "galton", "status": "ready"}
        assert client.post(prefix + "/call", json=payload).status_code == 401
        assert client.post(prefix + "/call", json=payload, headers={**headers, "Origin": "https://example.invalid"}).status_code == 403
        for invalid in ({**payload, "arguments": {"extra": 1}}, {**payload, "tool": "other"}, {**payload, "args": []}):
            assert client.post(prefix + "/call", json=invalid, headers=headers).status_code == 400
        for url in (prefix + "/" + name, prefix.upper() + "/" + name + "/", "/evaluation/api/ui/call"):
            assert client.post(url, json=payload, headers=headers).status_code == 404
        assert all(m.app is None for m in app.state.modules.values())
        assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == files

        from starlette.responses import JSONResponse

        async def capture(self, scope, receive, send):
            ordinary = json.loads((await receive())["body"])
            await JSONResponse(ordinary)(scope, receive, send)

        monkeypatch.setattr(NativeResponse, "__call__", capture)
        ordinary = {"name": tools[0]["name"], "arguments": {"example": "payload"}}
        assert client.post(prefix + "/call", json=ordinary, headers=headers).json() == ordinary


def test_choices_left_empty_by_a_power_cut_do_not_stop_the_app(tmp_path):
    from pygmalion_hoard.fusion.runtime import keep_choices, read_choices

    path, saved = tmp_path / "modules.json", {"enabled": ["uno"], "data_paths": {"uno": "E:/otra carpeta"}}
    assert read_choices(path) == {}
    keep_choices(path, saved)
    for broken in (b"", b'{"enab', bytes(40)):
        path.write_bytes(broken)
        assert read_choices(path) == saved
    (tmp_path / "modules.last.json").unlink()
    assert read_choices(path) == {} and (tmp_path / "modules.broken.json").exists()


def test_the_app_opens_at_its_work_and_functions_has_its_own_address(tmp_path, monkeypatch):
    from pygmalion_hoard.fusion import runtime
    app = create_app(data_dir=tmp_path, port=5202)
    with TestClient(app, base_url="http://127.0.0.1:5202") as client:
        where = lambda: client.get("/", follow_redirects=False).headers.get("location")
        assert where() is None and client.get("/functions").status_code == 200              # nothing on: the modules
        monkeypatch.setattr(app.state.modules["evaluation"], "app", object())
        assert where() == "/evaluation/"
        monkeypatch.setattr(app.state.modules["training"], "app", object())
        assert where() == "/training/"
        monkeypatch.setattr(runtime, "under_way", lambda module: module.spec["id"] == "evaluation")
        assert where() == "/evaluation/"                                                    # what is under way comes first
        monkeypatch.undo()
        assert client.get("/training/", follow_redirects=False).headers["location"] == "/functions#training"
