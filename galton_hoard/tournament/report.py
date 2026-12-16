"""The shareable report of a tournament: one self-contained page (no scripts, no outside files) and its Markdown version, in Spanish or English.

Every sentence is made from the table: what the focus loses is printed with the same weight as what it wins, and the method section states how the
numbers were obtained, including what limits them (repeated trials, builds that changed on the way, tasks left out of a second reading).
"""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any, Optional

T: dict[str, tuple[str, str]] = {
    "title": ("Torneo de arneses de agente", "Agent harness tournament"),
    "sub": ("Mismo modelo ({model}) y mismas {tasks} tareas para todos. Solo cambia el arnés.", "Same model ({model}) and same {tasks} tasks for everyone. Only the harness changes."),
    "h_finished": ("{focus} ha ganado a todos los arneses ({rivals} de {rivals})", "{focus} has beaten every harness ({rivals} of {rivals})"),
    "h_running": ("{focus} resuelve más tareas que su rival en {ahead} de {complete} duelos terminados", "{focus} solves more tasks than its rival in {ahead} of {complete} finished duels"),
    "h_empty": ("Todavía no hay resultados", "No results yet"),
    "h_tail": ("Empates: {tied}. Por detrás: {behind}.", "Ties: {tied}. Behind: {behind}."),
    "h_above": ("En la tabla general, {names} resuelve más que la última pasada completa de {focus} ({a} frente a {b}).", "In the overall table, {names} solves more than the last complete pass of {focus} ({a} against {b})."),
    "h_out": ("Eliminados: {eliminated} de {rivals}. Un rival cae tras {wins} duelos seguidos ganados sin perder ningún banco.", "Eliminated: {eliminated} of {rivals}. A rival is out after {wins} duels won in a row without losing a benchmark."),
    "all": ("Todos los arneses", "Every harness"),
    "all_note": ("Tareas resueltas. La barra lleva el intervalo de confianza del 95 %: cuando dos intervalos se solapan, la diferencia puede ser suerte.", "Solved tasks. The bar carries its 95 % confidence interval: where two intervals overlap, the difference may be luck."),
    "harness": ("Arnés", "Harness"), "total": ("Total", "Total"), "time": ("Min por tarea", "Min per task"), "out": ("Tokens generados", "Tokens generated"),
    "last_pass": ("pasada {duel}{label}; entre {low} y {high} en {n} pasadas completas", "pass {duel}{label}; between {low} and {high} over {n} complete passes"),
    "last_pass_one": ("pasada {duel}{label}", "pass {duel}{label}"),
    "duels": ("Duelo a duelo", "Duel by duel"),
    "duels_note": ("Primero {focus}, después el rival. ▲ gana {focus}, = empate, ▼ pierde {focus}. «p» es la prueba de signos sobre las tareas que resuelve solo uno de los dos: por encima de 0,05 la ventaja no es concluyente.",
                   "{focus} first, then the rival. ▲ {focus} wins, = tie, ▼ {focus} loses. “p” is the sign test on the tasks only one of them solves: above 0.05 the lead is not conclusive."),
    "duel": ("Duelo", "Duel"), "rival": ("Rival", "Rival"), "build": ("Versión de {focus}", "{focus} build"), "slower": ("Tiempo frente al rival", "Time against the rival"), "result": ("Resultado", "Result"),
    "won": ("Ganado", "Won"), "lost": ("Perdido", "Lost"), "not_won": ("No ganado", "Not won"), "running": ("En curso", "Running"), "not_started": ("Sin empezar", "Not started"),
    "lost_in": ("pierde {benches}", "loses {benches}"), "tied_total": ("empate en total", "tied in total"), "pending": ("{n} tareas de {total}", "{n} of {total} tasks"),
    "map": ("Tarea a tarea", "Task by task"), "map_note": ("Cada columna es una tarea. Relleno: resuelta. Hueco: no resuelta. Sin cuadro: sin resultado todavía.", "Each column is a task. Filled: solved. Hollow: not solved. No square: no result yet."),
    "gaps": ("Dónde pierde {focus}", "Where {focus} loses"), "gaps_none": ("Ninguna tarea la ha resuelto solo el rival.", "No task was solved by the rival alone."),
    "gaps_note": ("Tareas que el rival resolvió y {focus} no en ese duelo.", "Tasks the rival solved and {focus} did not in that duel."),
    "never": ("Nadie resuelve: {tasks}.", "Nobody solves: {tasks}."),
    "standings": ("Duelos ganados seguidos", "Duels won in a row"), "out_word": ("eliminado", "out"),
    "method": ("Cómo se ha medido", "How it was measured"), "notes": ("Incidencias anotadas", "Noted incidents"),
    "m_tasks": ("{n} tareas fijas: {parts}. Deciden las pruebas ocultas de cada tarea, no otro modelo.", "{n} fixed tasks: {parts}. The hidden tests of each task decide, not another model."),
    "m_same": ("Los ficheros de las tareas son idénticos en los dos lados en {same} de {shared} emparejamientos (huella comparada); mismo límite de tiempo, {limit} veces el de la tarea.",
               "The task files are identical on both sides in {same} of {shared} pairings (hash compared); same time limit, {limit} times the task's own."),
    "m_limits": ("Los límites de tiempo no son iguales en todos los ensayos: {limits} veces el de la tarea.", "Time limits are not equal in every trial: {limits} times the task's own."),
    "m_once": ("Un ensayo por tarea y pasada. Cada rival corre una sola pasada, que vale para todos sus duelos; {focus} repite las {n} tareas en cada duelo.",
               "One trial per task and pass. Each rival runs a single pass that serves all its duels; {focus} runs the {n} tasks again in every duel."),
    "m_builds": ("{focus} cambió entre duelos ({n} versiones) después de ver estos mismos resultados, y los rivales no. Los duelos posteriores no miden tareas nunca vistas.",
                 "{focus} changed between duels ({n} builds) after seeing these same results, and the rivals did not. Later duels do not measure unseen tasks."),
    "m_mixed": ("{duel}: {focus} usó más de una versión en la misma pasada ({builds}).", "{duel}: {focus} used more than one build within the pass ({builds})."),
    "m_repeat": ("{who}, {task}: {n} ensayos con veredicto ({marks}); cuenta el último.", "{who}, {task}: {n} trials with a verdict ({marks}); the last one counts."),
    "m_norepeat": ("Ninguna tarea tiene más de un veredicto por pasada.", "No task has more than one verdict per pass."),
    "m_left": ("Ensayos que no llegaron a empezar por fallos de red o de contenedor: {n}. Se repitieron y no cuentan para nadie.", "Trials that never started because of network or container failures: {n}. They were run again and count for nobody."),
    "m_time": ("El tiempo es el del agente trabajando, sin instalación ni pruebas. Depende de cuántos ensayos compartían el servidor en ese momento, así que sirve para comparar órdenes de magnitud.",
               "Time is the agent at work, without installation or tests. It depends on how many trials shared the server at that moment, so read it as an order of magnitude."),
    "m_tokens": ("Sin datos de tokens de: {names} (su adaptador no los informa).", "No token data from: {names} (their adapter does not report it)."),
    "m_without": ("{duel} sin las tareas anotadas ({excluded}): {focus} {a}–{b} {rival}, sobre {n}.", "{duel} without the noted tasks ({excluded}): {focus} {a}–{b} {rival}, out of {n}."),
    "pass": ("acierto", "pass"), "fail": ("fallo", "fail"), "versions": ("Versiones de los rivales: {list}.", "Rival versions: {list}."),
    "stamp": ("Último ensayo contado: {when} (UTC).", "Last trial counted: {when} (UTC)."), "nodata": ("sin dato", "no data"),
}


class _Words:
    def __init__(self, lang: str):
        self.i = 0 if lang != "en" else 1
        self.lang = "es" if self.i == 0 else "en"

    def __call__(self, key: str, **params: Any) -> str:
        text = T[key][self.i]
        for k, v in params.items():
            text = text.replace("{" + k + "}", str(v))
        return text

    def num(self, value: Optional[float], digits: int = 1) -> str:
        if value is None:
            return "—"
        text = f"{value:,.{digits}f}"
        return text.replace(",", " ").replace(".", ",") if self.i == 0 else text


def _p(w: _Words, total: dict[str, Any]) -> str:
    if not total["n"]:
        return "—"
    return "<" + w.num(0.001, 3) if total["p"] < 0.001 else w.num(total["p"], 3)


def proper(name: str) -> str:
    return name[:1].upper() + name[1:]


def short(task: str) -> str:
    """``org__repo-123`` -> ``repo-123``: the part a person recognises."""
    return task.split("__", 1)[1] if "__" in task else task


MARK = {"win": "▲", "tie": "=", "loss": "▼"}


def facts(data: dict[str, Any], lang: str = "es") -> dict[str, Any]:
    """The sentences shared by the page, the Markdown and the app's screen: headline, method and notes."""
    w = _Words(lang)
    tally, focus = data["tally"], proper(data["focus"])
    benches = {b["id"]: b["title"] for b in data["benchmarks"]}
    if data["state"] == "empty":
        head, tail = w("h_empty"), ""
    elif data["state"] == "finished":
        head, tail = w("h_finished", focus=focus, rivals=tally["rivals"]), ""
    else:
        head, tail = w("h_running", focus=focus, ahead=tally["ahead"], complete=tally["complete"]), w("h_tail", tied=tally["tied"], behind=tally["behind"])
    tail = " ".join(x for x in (tail, w("h_out", eliminated=tally["eliminated"], rivals=tally["rivals"], wins=data["wins_needed"])) if x) if data["tasks"] else ""
    own = next((h["cells"]["total"] for h in data["harnesses"] if h["focus"]), None)
    above = [h for h in data["harnesses"] if own and not h["focus"] and (h["cells"]["total"]["rate"] or 0) > (own["rate"] or 0)]
    if above:
        tail += " " + w("h_above", names=", ".join(h["name"] for h in above), focus=focus, a=" / ".join(str(h["cells"]["total"]["passed"]) for h in above), b=own["passed"])
    method: list[str] = []
    if data["tasks"]:
        method.append(w("m_tasks", n=data["tasks"], parts=", ".join(f"{b['tasks']} {b['title']}" for b in data["benchmarks"])))
        shared = sum(d["total"]["n"] for d in data["duels"])
        limits = sorted({x for d in data["duels"] for x in d["checks"]["time_limits"]})
        if shared:
            method.append(w("m_same", same=sum(d["checks"]["same_task_files"] for d in data["duels"]), shared=shared, limit=w.num(limits[0], 0) if limits else "1"))
        if len(limits) > 1:
            method.append(w("m_limits", limits=", ".join(w.num(x, 1) for x in limits)))
        method.append(w("m_once", focus=focus, n=data["tasks"]))
        if data["focus_builds"] > 1:
            method.append(w("m_builds", focus=focus, n=data["focus_builds"]))
        for d in data["duels"]:
            if len(d["builds"]["focus"]) > 1:
                method.append(w("m_mixed", duel=d["id"], focus=focus, builds=", ".join(f"{k}: {v}" for k, v in d["builds"]["focus"].items())))
        repeats, left, seen = [], 0, set()
        for d in data["duels"]:
            for side, name in (("focus", data["focus"]), ("rival", d["rival"])):
                if side == "rival" and name in seen:
                    continue
                seen.add(name if side == "rival" else "")
                left += d["left_out"][side]
                for r in d["repeats"][side]:
                    who = f"{proper(name)} ({d['id']})" if side == "focus" else name
                    repeats.append(w("m_repeat", who=who, task=short(r["task"]), n=len(r["attempts"]), marks=", ".join(w("pass" if a["passed"] else "fail") for a in r["attempts"])))
        method += repeats or [w("m_norepeat")]
        if left:
            method.append(w("m_left", n=left))
        method.append(w("m_time"))
        silent = [h["name"] for h in data["harnesses"] if h["cells"]["total"]["tokens_out_mean"] is None]
        if silent:
            method.append(w("m_tokens", names=", ".join(silent)))
        rivals = [f"{h['name']} {' / '.join(h['builds'])}" for h in data["harnesses"] if not h["focus"]]
        if rivals:
            method.append(w("versions", list="; ".join(rivals)))
    notes = [(f"{n['duel']}: " if n.get("duel") else "") + ((n.get("text_en") if w.i else "") or n["text"]) for n in data["notes"]]
    for d in data["duels"]:
        s = d["without_noted"]
        if s:
            notes.append(w("m_without", duel=d["id"], excluded=s["excluded"], focus=focus, a=s["focus"], b=s["rival"], rival=d["rival"], n=s["n"]))
    gaps = [{"duel": d["id"], "rival": d["rival"], "tasks": d["total"]["rival_only"]} for d in data["duels"] if d["total"]["rival_only"]]
    never = [short(x["task"]) for x in data["never_solved"]]
    return {"headline": head, "tail": tail, "subtitle": w("sub", model=", ".join(data["models"]) or "—", tasks=data["tasks"]), "method": method, "notes": notes, "gaps": gaps,
            "never": w("never", tasks=", ".join(never)) if never else "", "benchmarks": benches}


def _result(w: _Words, d: dict[str, Any], benches: dict[str, str]) -> str:
    text = w(d["outcome"])
    if d["outcome"] in ("not_won", "lost"):
        why = [w("tied_total")] if d["total"]["result"] == "tie" else []
        if d["lost_benchmarks"]:
            why.append(w("lost_in", benches=", ".join(benches.get(b, b) for b in d["lost_benchmarks"])))
        text += f" ({'; '.join(why)})" if why else ""
    elif d["outcome"] == "running":
        text += " (" + w("pending", n=d["total"]["n"], total=d["total"]["n"] + d["pending"]["focus"] + d["pending"]["rival"]) + ")"
    return text


def _pass_line(w: _Words, h: dict[str, Any]) -> str:
    label = f" · {h['label']}" if h["label"] else ""
    n = sum(1 for p in h["passes"] if p["complete"])
    if h["spread"] and n > 1:
        return w("last_pass", duel=h["duel"], label=label, low=h["spread"][0], high=h["spread"][1], n=n)
    return w("last_pass_one", duel=h["duel"], label=label)


def _build(d: dict[str, Any]) -> str:
    builds = " + ".join(d["builds"]["focus"]) or "—"
    return f"{d['label']} ({builds})" if d["label"] else builds


CSS = """
:root{--ink:#191919;--soft:#5c5c5c;--line:#e2e2e2;--plane:#f6f6f4;--card:#fff;--focus:#257de0;--other:#9c9c9c;--bad:#b92c2d;--good:#006c10}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--plane);color:var(--ink);font:15px/1.5 system-ui,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1120px;margin:0 auto;padding:36px 20px 44px}
.over{color:var(--soft);margin:0 0 6px}h1{font-size:31px;line-height:1.18;margin:0 0 10px;letter-spacing:-.015em;text-wrap:balance;max-width:24em}
h2{font-size:19px;margin:0 0 4px}section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px 22px;margin-top:18px}
p{margin:0 0 8px}.soft{color:var(--soft)}.lede{font-size:16px;max-width:52em}.small{font-size:13px}
.scroll{overflow-x:auto;margin-top:10px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{font-weight:600;text-align:left;color:var(--soft);font-size:13px;vertical-align:bottom}th,td{padding:8px 12px 8px 0;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:0}td{vertical-align:middle}.r{text-align:right}.nw{white-space:nowrap}
.name{font-weight:600}.name.f{color:var(--focus)}.bar{position:relative;height:14px;min-width:190px;background:#efefef;border-radius:0 4px 4px 0}
.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:0 4px 4px 0;background:var(--other)}.f .bar i{background:var(--focus)}
.bar b{position:absolute;top:6px;height:2px;background:var(--ink)}.bar b:before,.bar b:after{content:"";position:absolute;top:-3px;width:2px;height:8px;background:var(--ink)}.bar b:before{left:0}.bar b:after{right:0}
.loss{color:var(--bad);font-weight:700}.win{color:var(--good)}
.map{border-collapse:separate;border-spacing:0;width:auto}.map th,.map td{border:0;padding:2px 0}.map .who{padding-right:14px;white-space:nowrap;text-align:left;font-size:13px;color:var(--ink)}
.map .gap{width:16px;min-width:16px}.sq{display:block;width:13px;height:13px;margin:1px 1.5px;border-radius:3px}.sq.y{background:#7d7d7d}.sq.n{border:1.5px solid #b5b5b5}.f .sq.y{background:var(--focus)}.f .sq.n{border-color:var(--focus)}
ul{margin:8px 0 0;padding-left:20px}li{margin:4px 0}dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:10px 0 0}dt{font-weight:600}dd{margin:0}
footer{color:var(--soft);font-size:13px;margin-top:18px}
@media(max-width:640px){main{padding:22px 12px}h1{font-size:24px}section{padding:16px 14px}dl{grid-template-columns:1fr}dd{margin-bottom:6px}}
@media print{body{background:#fff}section{break-inside:avoid}}
"""


def html(data: dict[str, Any], lang: str = "es") -> str:
    w, e = _Words(lang), escape
    f = facts(data, lang)
    focus, benches = proper(data["focus"]), f["benchmarks"]
    ids = [b["id"] for b in data["benchmarks"]]
    out = [f"<!DOCTYPE html><html lang=\"{w.lang}\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
           f"<title>{e(w('title'))}</title><style>{CSS}</style></head><body><main>",
           f"<p class=\"over\">{e(w('title'))}</p><h1>{e(f['headline'])}</h1><p class=\"lede\">{e(f['subtitle'])} {e(f['tail'])}</p>"]
    if data["tasks"]:
        # every harness
        out.append(f"<section><h2>{e(w('all'))}</h2><p class=\"soft small\">{e(w('all_note'))}</p><div class=\"scroll\"><table><thead><tr><th>{e(w('harness'))}</th>"
                   + "".join(f"<th class=\"r\">{e(benches[b])}</th>" for b in ids)
                   + f"<th class=\"r\">{e(w('total'))}</th><th></th><th class=\"r\">{e(w('time'))}</th><th class=\"r\">{e(w('out'))}</th></tr></thead><tbody>")
        for h in data["harnesses"]:
            c = h["cells"]["total"]
            low, high = (100 * x if x is not None else 0 for x in c["ci"])
            note = f"<div class=\"soft small\">{e(_pass_line(w, h))}</div>" if h["focus"] else ""
            out.append(f"<tr class=\"{'f' if h['focus'] else ''}\"><td><span class=\"name{' f' if h['focus'] else ''}\">{e(proper(h['name']) if h['focus'] else h['name'])}</span>{note}</td>"
                       + "".join(f"<td class=\"r nw\">{h['cells'][b]['passed']}/{h['cells'][b]['n']}</td>" for b in ids)
                       + f"<td class=\"r nw\"><b>{c['passed']}/{c['n']}</b></td><td><div class=\"bar\" title=\"{w.num(low, 0)}–{w.num(high, 0)} %\"><i style=\"width:{100 * (c['rate'] or 0):.1f}%\"></i>"
                       f"<b style=\"left:{low:.1f}%;width:{max(0, high - low):.1f}%\"></b></div></td>"
                       f"<td class=\"r\">{w.num(c['agent_s_mean'] / 60 if c['agent_s_mean'] else None)}</td><td class=\"r nw\">{w.num(c['tokens_out_mean'], 0) if c['tokens_out_mean'] is not None else e(w('nodata'))}</td></tr>")
        out.append("</tbody></table></div></section>")
        # duels
        out.append(f"<section><h2>{e(w('duels'))}</h2><p class=\"soft small\">{e(w('duels_note', focus=focus))}</p><div class=\"scroll\"><table><thead><tr><th>{e(w('duel'))}</th><th>{e(w('rival'))}</th>"
                   f"<th>{e(w('build', focus=focus))}</th>" + "".join(f"<th class=\"r\">{e(benches[b])}</th>" for b in ids)
                   + f"<th class=\"r\">{e(w('total'))}</th><th class=\"r\">p</th><th class=\"r\">{e(w('slower'))}</th><th>{e(w('result'))}</th></tr></thead><tbody>")
        for d in data["duels"]:
            cell = lambda v: "<td class=\"r\">—</td>" if not v["n"] else f"<td class=\"r nw {v['result']}\">{v['focus']}–{v['rival']} {MARK[v['result']]}</td>"  # noqa: E731
            out.append(f"<tr><td class=\"nw\">{e(d['id'])}</td><td class=\"name\">{e(d['rival'])}</td><td class=\"small\">{e(_build(d))}</td>" + "".join(cell(b) for b in d["benchmarks"]) + cell(d["total"])
                       + f"<td class=\"r\">{e(_p(w, d['total']))}</td><td class=\"r\">{'×' + w.num(d['time_ratio'], 1) if d['time_ratio'] else '—'}</td><td>{e(_result(w, d, benches))}</td></tr>")
        out.append("</tbody></table></div><p class=\"small\" style=\"margin-top:10px\"><b>" + e(w("standings")) + ":</b> "
                   + e("; ".join(f"{s['rival']} {w('out_word') if s['eliminated'] else str(s['streak']) + '/' + str(s['wins_needed'])}" for s in data["standings"])) + "</p></section>")
        # the map
        rows, tasks = data["grid"]["rows"], data["grid"]["tasks"]
        out.append(f"<section><h2>{e(w('map'))}</h2><p class=\"soft small\">{e(w('map_note'))}</p><div class=\"scroll\"><table class=\"map\"><thead><tr><th></th>"
                   + "".join(f"<th colspan=\"{sum(1 for t in tasks if t['benchmark'] == b)}\">{e(benches[b])}</th><th class=\"gap\"></th>" for b in ids) + "</tr></thead><tbody>")
        for i, r in enumerate(rows):
            name = f"{focus} · {r['duel']}" if r["focus"] else r["name"]
            line = [f"<tr class=\"{'f' if r['focus'] else ''}\"><th class=\"who\">{e(name)}</th>"]
            for b in ids:
                for t in (t for t in tasks if t["benchmark"] == b):
                    m = t["marks"][i]
                    what = "" if m is None else w("pass" if m else "fail")
                    line.append("<td></td>" if m is None else f"<td><span class=\"sq {'y' if m else 'n'}\" role=\"img\" title=\"{e(short(t['task']))}: {what}\" aria-label=\"{e(short(t['task']))}: {what}\"></span></td>")
                line.append("<td class=\"gap\"></td>")
            out.append("".join(line) + "</tr>")
        out.append("</tbody></table></div>" + (f"<p class=\"small\" style=\"margin-top:10px\">{e(f['never'])}</p>" if f["never"] else "") + "</section>")
        # losses
        out.append(f"<section><h2>{e(w('gaps', focus=focus))}</h2>")
        if f["gaps"]:
            out.append(f"<p class=\"soft small\">{e(w('gaps_note', focus=focus))}</p><dl>" + "".join(
                f"<dt>{e(g['duel'])} · {e(g['rival'])}</dt><dd>{e(', '.join(short(t['task']) for t in g['tasks']))}</dd>" for g in f["gaps"]) + "</dl></section>")
        else:
            out.append(f"<p>{e(w('gaps_none'))}</p></section>")
    if f["method"]:
        out.append(f"<section><h2>{e(w('method'))}</h2><ul>" + "".join(f"<li>{e(m)}</li>" for m in f["method"]) + "</ul>")
        if f["notes"]:
            out.append(f"<h2 style=\"margin-top:18px\">{e(w('notes'))}</h2><ul>" + "".join(f"<li>{e(m)}</li>" for m in f["notes"]) + "</ul>")
        out.append("</section>")
    out.append(f"<footer>{e(w('stamp', when=_when(data['last'], w)))}</footer></main></body></html>")
    return "".join(out)


def _when(iso: str, w: _Words) -> str:
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%d-%m-%Y %H:%M" if w.i == 0 else "%Y-%m-%d %H:%M")
    except ValueError:
        return "—"


def markdown(data: dict[str, Any], lang: str = "es") -> str:
    w = _Words(lang)
    f = facts(data, lang)
    focus, benches = proper(data["focus"]), f["benchmarks"]
    ids = [b["id"] for b in data["benchmarks"]]
    out = [f"# {w('title')}", "", f"**{f['headline']}.** {f['tail']}", "", f["subtitle"], ""]
    if data["tasks"]:
        head = [w("harness"), *(benches[b] for b in ids), w("total"), w("time"), w("out")]
        out += [f"## {w('all')}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for h in data["harnesses"]:
            c = h["cells"]["total"]
            name = f"**{focus}** ({_pass_line(w, h)})" if h["focus"] else h["name"]
            out.append("| " + " | ".join([name, *(f"{h['cells'][b]['passed']}/{h['cells'][b]['n']}" for b in ids), f"**{c['passed']}/{c['n']}**",
                                          w.num(c["agent_s_mean"] / 60 if c["agent_s_mean"] else None), w.num(c["tokens_out_mean"], 0)]) + " |")
        head = [w("duel"), w("rival"), w("build", focus=focus), *(benches[b] for b in ids), w("total"), "p", w("slower"), w("result")]
        out += ["", f"## {w('duels')}", "", w("duels_note", focus=focus), "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for d in data["duels"]:
            cells = [f"{v['focus']}–{v['rival']} {MARK[v['result']]}" if v["n"] else "—" for v in [*d["benchmarks"], d["total"]]]
            out.append("| " + " | ".join([d["id"], d["rival"], _build(d), *cells, _p(w, d["total"]),
                                          "×" + w.num(d["time_ratio"], 1) if d["time_ratio"] else "—", _result(w, d, benches)]) + " |")
        out += ["", f"## {w('gaps', focus=focus)}", ""]
        out += [f"- {g['duel']} · {g['rival']}: {', '.join(short(t['task']) for t in g['tasks'])}" for g in f["gaps"]] or [w("gaps_none")]
        out += ["", f["never"]] if f["never"] else []
        out += ["", f"## {w('method')}", "", *(f"- {m}" for m in f["method"])]
        out += ["", f"## {w('notes')}", "", *(f"- {m}" for m in f["notes"])] if f["notes"] else []
    return "\n".join([*out, "", w("stamp", when=_when(data["last"], w)), ""])
