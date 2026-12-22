import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { num } from "../format.js";
import { ArtifactSelect, useArtifacts } from "../components/cards.jsx";
import { Busy, Check, Chip, Drawer, Empty, ErrorBox, Field, KV, Modal, PageHead, Rel, Section, Seg, useBusy, useLoad } from "../components/ui.jsx";

const pct = (v, lang) => (v == null ? "—" : `${num(v * 100, 0, lang)} %`);
const range = (m, lang) => (m?.interval ? `${num(m.interval[0] * 100, 0, lang)} – ${num(m.interval[1] * 100, 0, lang)}` : "");

// A value with its interval on a common scale: the dot is what was measured, the line is what chance allows.
function Span({ measure, low = 0.5, high = 1, mark, label }) {
  if (!measure || measure.value == null) return <span className="help">—</span>;
  const x = (v) => Math.max(0, Math.min(100, ((v - low) / (high - low)) * 100));
  const [a, b] = measure.interval || [measure.value, measure.value];
  return (
    <svg className="rv-span" viewBox="0 0 100 14" preserveAspectRatio="none" role="img" aria-label={label}>
      <line x1="0" x2="100" y1="7" y2="7" className="rv-track" />
      {mark != null && <line x1={x(mark)} x2={x(mark)} y1="1" y2="13" className="rv-mark" />}
      <line x1={x(a)} x2={x(b)} y1="7" y2="7" className="rv-interval" />
      <rect x={x(measure.value) - 0.9} width="1.8" y="2" height="10" className="rv-value" />
    </svg>
  );
}

function Systems({ view, picked, setPicked, selected, setSelected, onServe, onForget, busy }) {
  const { t, lang } = useApp();
  const report = view.report;
  const measured = Object.fromEntries((report?.systems || []).map((s) => [s.name, s]));
  const base = measured[report?.baseline]?.values?.auroc?.value;
  const rows = [...view.systems].sort((a, b) => (measured[b.name]?.values?.auroc?.value ?? -1) - (measured[a.name]?.values?.auroc?.value ?? -1));
  if (!rows.length) return <Empty>{t("rv_no_systems")}</Empty>;
  return (
    <div className="panel rv-scroll">
      <table className="rv-table">
        <thead>
          <tr>
            <th aria-label={t("rv_mix")} />
            <th>{t("rv_system")}</th>
            <th className="r" title={t("rv_order_hint")}>{t("rv_order")}</th>
            <th className="rv-wide" />
            <th className="r" title={t("rv_firm_hint")}>{t("rv_firm")}</th>
            <th className="r" title={t("rv_precision_hint")}>{t("rv_precision")}</th>
            <th className="r" title={t("rv_recall_hint")}>{t("rv_recall")}</th>
            <th className="r">{t("rv_alerts")}</th>
            <th>{t("rv_versus")}</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((s) => {
            const m = measured[s.name];
            const v = m?.values || {};
            const d = m?.against?.auroc;
            const serving = view.serving?.system === s.name && view.serving?.experiment === view.summary.name;
            return (
              <tr key={s.name} aria-selected={selected === s.name}>
                <td><input type="checkbox" checked={picked.includes(s.name)} aria-label={`${t("rv_mix")}: ${s.name}`} onChange={(e) => setPicked(e.target.checked ? [...picked, s.name] : picked.filter((x) => x !== s.name))} /></td>
                <td><button type="button" className="rv-link" onClick={() => setSelected(s.name)}>{s.name}</button>{serving && <Chip className={view.serving.enabled ? "chip-ok" : ""}>{t(view.serving.enabled ? "rv_answering" : "rv_chosen_off")}</Chip>}</td>
                <td className="r num" title={range(v.auroc, lang)}>{v.auroc?.value == null ? "—" : num(v.auroc.value, 3, lang)}</td>
                <td className="rv-wide"><Span measure={v.auroc} mark={base} label={t("rv_interval", { range: range(v.auroc, lang) })} /></td>
                <td className="r num" title={range(m?.firm?.auroc, lang)}>{m?.firm?.auroc?.value == null ? "—" : num(m.firm.auroc.value, 3, lang)}</td>
                <td className="r num" title={range(v.precision, lang)}>{pct(v.precision?.value, lang)}</td>
                <td className="r num" title={range(v.recall, lang)}>{pct(v.recall?.value, lang)}</td>
                <td className="r num">{pct(v.alerts?.value, lang)}</td>
                <td>{s.name === report?.baseline ? <span className="help">{t("rv_is_base")}</span> : d ? <span title={d.interval?.map((x) => num(x, 3, lang)).join(" – ")}>{d.clear ? t("rv_beats") : t(d.interval?.[1] < 0 ? "rv_loses" : "rv_unclear")}</span> : <span className="help">{t(s.sample ? "rv_sampled" : "rv_not_compared")}</span>}</td>
                <td className="r rv-actions">
                  {m && ["numbers", "blend", "model"].includes(s.kind) && !serving && <Busy className="btn btn-sm" busy={busy[`serve-${s.name}`]} onClick={() => onServe(s.name, true)}>{t("rv_serve")}</Busy>}
                  <button type="button" className="btn btn-sm" onClick={() => onForget(s.name)}>{t("rv_forget")}</button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Detail({ system, lang, t }) {
  const bins = system.calibration?.bins || [];
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="panel rv-scroll">
        <table className="rv-table">
          <caption>{t("rv_by_repo")}</caption>
          <thead><tr><th>{t("rv_repo")}</th><th className="r">{t("rv_deliveries")}</th><th className="r">{t("rv_with_changes")}</th><th className="r">{t("rv_order")}</th><th className="r">{t("rv_precision")}</th><th className="r">{t("rv_recall")}</th></tr></thead>
          <tbody>
            {(system.groups || []).map((g) => (
              <tr key={g.label}><td>{g.label}</td><td className="r num">{g.n}</td><td className="r num">{g.positives}</td><td className="r num" title={g.values.auroc?.interval?.map((x) => num(x, 2, lang)).join(" – ")}>{g.values.auroc?.value == null ? "—" : num(g.values.auroc.value, 2, lang)}</td><td className="r num">{pct(g.values.precision?.value, lang)}</td><td className="r num">{pct(g.values.recall?.value, lang)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="panel rv-scroll">
        <table className="rv-table">
          <caption>{t("rv_calibration", { gap: num((system.calibration?.ece || 0) * 100, 1, lang) })}</caption>
          <thead><tr><th className="r">{t("rv_said")}</th><th className="r">{t("rv_happened")}</th><th className="rv-wide" /><th className="r">{t("rv_deliveries")}</th></tr></thead>
          <tbody>
            {bins.map((b, i) => (
              <tr key={i}><td className="r num">{pct(b.said, lang)}</td><td className="r num">{pct(b.happened, lang)}</td><td className="rv-wide"><Span measure={{ value: b.happened }} low={0} high={1} mark={b.said} label={`${pct(b.said, lang)} / ${pct(b.happened, lang)}`} /></td><td className="r num">{b.n}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Cases({ experiment, system, onOpen }) {
  const { t, lang, version } = useApp();
  const [only, setOnly] = useState("");
  const [offset, setOffset] = useState(0);
  const { data, error } = useLoad(() => api.call("reviews_view", { experiment, ...(system ? { system } : { cases: true }), only, offset, limit: 40 }), [experiment, system, only, offset, version]);
  return (
    <Section id="rv-cases" title={t("rv_cases")} count={data?.total} actions={<Seg value={only} onChange={(v) => { setOnly(v); setOffset(0); }} label={t("rv_cases")} options={[{ value: "", label: t("rv_all") }, { value: "changes", label: t("rv_sent_back") }, { value: "approved", label: t("rv_approved") }]} />}>
      <ErrorBox error={error} />
      {data && (
        <div className="panel rv-scroll">
          <table className="rv-table">
            <thead><tr><th>{t("rv_delivery")}</th><th>{t("rv_title")}</th><th>{t("rv_repo")}</th><th className="r">{t("rv_probability")}</th><th>{t("rv_outcome")}</th></tr></thead>
            <tbody>
              {data.cases.map((c) => (
                <tr key={c.id}>
                  <td className="num"><button type="button" className="rv-link" onClick={() => onOpen(c.id)}>{`#${c.task} r${c.revision}`}</button></td>
                  <td className="rv-title">{c.title}</td>
                  <td>{c.repo.replaceAll("\\", "/").split("/").pop()}</td>
                  <td className="r num">{c.score == null ? "—" : pct(c.score, lang)}</td>
                  <td title={c.reason}>{c.y ? t("rv_sent_back") : t("rv_approved")}{c.routine ? `, ${t("rv_routine")}` : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {data.total > 40 && (
            <div className="flex items-center justify-end gap-2 pt-2">
              <button type="button" className="btn btn-sm" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 40))}>{t("rv_previous")}</button>
              <span className="help num">{`${offset + 1}–${Math.min(data.total, offset + 40)}`}</span>
              <button type="button" className="btn btn-sm" disabled={offset + 40 >= data.total} onClick={() => setOffset(offset + 40)}>{t("rv_next")}</button>
            </div>
          )}
        </div>
      )}
    </Section>
  );
}

function CaseDrawer({ experiment, id, onClose }) {
  const { t, lang } = useApp();
  const { data, error } = useLoad(() => api.call("reviews_view", { experiment, case: id }), [experiment, id]);
  return (
    <Drawer title={data ? `#${data.task} r${data.revision}, ${data.title}` : id} onClose={onClose}>
      <ErrorBox error={error} />
      {data && (
        <>
          <KV items={[[t("rv_outcome"), data.y ? t("rv_sent_back") : t("rv_approved")], [t("rv_reason"), data.reason], [t("rv_repo"), data.repo], [t("rv_date"), <Rel key="d" ts={data.created} />], ...Object.entries(data.said).map(([k, v]) => [k, pct(v, lang)])]} />
          <pre className="rv-text">{data.text}</pre>
        </>
      )}
    </Drawer>
  );
}

function BuildDialog({ onClose, onBuild, busy, defaults }) {
  const { t } = useApp();
  const [form, setForm] = useState({ name: "revisiones", board: defaults.board, repos: defaults.repos });
  const field = (key) => ({ className: "field", value: form[key], onChange: (e) => setForm({ ...form, [key]: e.target.value }) });
  return (
    <Modal title={t("rv_build")} onClose={onClose} wide>
      <Field label={t("rv_name")}><input {...field("name")} /></Field>
      <Field label={t("set_reviews_board")}><input {...field("board")} /></Field>
      <Field label={t("set_reviews_repos")} hint={t("sethint_reviews_repos")}><input {...field("repos")} /></Field>
      <div className="flex justify-end gap-2">
        <button type="button" className="btn" onClick={onClose}>{t("cancel")}</button>
        <Busy className="btn btn-primary" busy={busy} disabled={!form.board.trim() || !form.name.trim()} onClick={() => onBuild({ name: form.name.trim(), board: form.board.trim(), repos: form.repos.split(";").map((x) => x.trim()).filter(Boolean) })}>{t("rv_build")}</Busy>
      </div>
    </Modal>
  );
}

function Work({ view, picked, run, busy, done }) {
  const { t } = useApp();
  const experiment = view.summary.name;
  const { data: models } = useArtifacts(["base"]);
  const [embedding, setEmbedding] = useState("");
  const [model, setModel] = useState("");
  const [withBase, setWithBase] = useState(false);
  const [base, setBase] = useState("");
  const [epochs, setEpochs] = useState(2);
  const [everything, setEverything] = useState(false);
  const [history, setHistory] = useState(false);
  const [server, setServer] = useState({ url: "", model: "", sample: 200, mode: "letters" });
  const go = (key, tool, args) => run(key, async () => done(await api.call(tool, { experiment, ...args })));
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <form className="panel space-y-3" onSubmit={(e) => { e.preventDefault(); go("train", "reviews_train", { base, epochs: Number(epochs), everything, history }); }}>
        <h3>{t("rv_train")}</h3>
        <ArtifactSelect label={t("rv_base")} kinds={["base", "merged"]} value={base} onChange={setBase} />
        <div className="flex flex-wrap items-end gap-4">
          <Field label={t("rv_epochs")}><input className="field" type="number" min="0.1" max="20" step="0.1" value={epochs} onChange={(e) => setEpochs(e.target.value)} /></Field>
          <Check checked={everything} onChange={setEverything}>{t("rv_everything")}</Check>
          <Check checked={history} onChange={setHistory}>{t("rv_history")}</Check>
        </div>
        <Busy type="submit" className="btn btn-primary" busy={busy.train} disabled={!base}>{t("rv_train")}</Busy>
      </form>
      <form className="panel space-y-3" onSubmit={(e) => { e.preventDefault(); go("model", "reviews_score", { what: "model", model, with_base: withBase }); }}>
        <h3>{t("rv_ask_model")}</h3>
        <ArtifactSelect label={t("rv_model")} kinds={["adapter", "base", "merged"]} value={model} onChange={setModel} />
        <div><Check checked={withBase} onChange={setWithBase}>{t("rv_with_base")}</Check></div>
        <Busy type="submit" className="btn" busy={busy.model} disabled={!model}>{t("rv_ask")}</Busy>
      </form>
      <form className="panel space-y-3" onSubmit={(e) => { e.preventDefault(); go("simple", "reviews_score", { what: "simple", embedding }); }}>
        <h3>{t("rv_simple")}</h3>
        <Field label={t("rv_embedding")}><select className="field" value={embedding} onChange={(e) => setEmbedding(e.target.value)}><option value="">{t("rv_only_numbers")}</option>{(models || []).filter((m) => /embed/i.test(m.name)).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></Field>
        <div className="flex flex-wrap gap-2">
          <Busy type="submit" className="btn" busy={busy.simple}>{t("rv_measure")}</Busy>
          <Busy className="btn" busy={busy.blend} disabled={picked.length < 2} onClick={() => go("blend", "reviews_score", { what: "blend", systems: picked })}>{t("rv_blend", { n: picked.length })}</Busy>
        </div>
      </form>
      <form className="panel space-y-3" onSubmit={(e) => { e.preventDefault(); go("server", "reviews_score", { what: "server", server: { url: server.url.trim(), model: server.model.trim(), mode: server.mode }, name: server.mode === "number" ? `${server.model.trim()} pensando` : "", sample: Number(server.sample) }); }}>
        <h3>{t("rv_ask_server")}</h3>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label={t("rv_url")}><input className="field" placeholder="http://127.0.0.1:8000" value={server.url} onChange={(e) => setServer({ ...server, url: e.target.value })} /></Field>
          <Field label={t("rv_model")}><input className="field" value={server.model} onChange={(e) => setServer({ ...server, model: e.target.value })} /></Field>
          <Field label={t("rv_sample")}><input className="field" type="number" min="0" max="5000" value={server.sample} onChange={(e) => setServer({ ...server, sample: e.target.value })} /></Field>
          <Field label={t("rv_mode")}><select className="field" value={server.mode} onChange={(e) => setServer({ ...server, mode: e.target.value })}><option value="letters">{t("rv_mode_letters")}</option><option value="number">{t("rv_mode_number")}</option></select></Field>
        </div>
        <Busy type="submit" className="btn" busy={busy.server} disabled={!server.url.trim() || !server.model.trim()}>{t("rv_ask")}</Busy>
      </form>
    </div>
  );
}

export default function Revisor() {
  const { t, lang, notify, changed, confirm, version } = useApp();
  const [busy, run] = useBusy();
  const [experiment, setExperiment] = useState("");
  const [selected, setSelected] = useState("");
  const [picked, setPicked] = useState([]);
  const [open, setOpen] = useState("");
  const [building, setBuilding] = useState(false);
  const [precision, setPrecision] = useState("");
  const { data: view, error, reload } = useLoad(() => api.call("reviews_view", { experiment, detail: true }), [experiment, version]);
  const { data: settings } = useLoad(() => api.call("settings_get", {}), []);
  const summary = view?.summary;
  const serving = view?.serving;
  const measured = view?.report?.systems?.find((s) => s.name === selected);
  const done = (answer) => {
    if (answer?.job?.id) { notify(t("job_started", { id: answer.job.id })); changed(); } else { reload(); }
  };
  const build = (spec) => run("build", async () => {
    await api.call("settings_set", { values: { "reviews.board": spec.board, "reviews.repos": spec.repos.join(";") } });
    done(await api.call("reviews_build", spec));
    setBuilding(false);
  });
  const compare = () => run("compare", async () => { await api.call("reviews_report", { experiment: summary.name, ...(precision ? { precision: Number(precision) } : {}) }); reload(); });
  const serve = (system, enabled) => run(`serve-${system}`, async () => { await api.call("reviews_serve", { experiment: summary?.name || "", system, enabled }); reload(); });
  const forget = async (system) => {
    if (await confirm({ title: t("rv_forget"), message: t("rv_forget_ask", { system }) })) run("forget", async () => { await api.call("reviews_forget", { experiment: summary.name, system, confirm: true }); reload(); });
  };
  const part = (p) => `${num(p.n, 0, lang)}, ${pct(p.changes / Math.max(1, p.n), lang)}`;
  return (
    <div className="space-y-6">
      <PageHead title={t("nav_reviewer")} actions={<>
        {(view?.experiments || []).length > 1 && <select className="field" style={{ width: "auto" }} aria-label={t("rv_experiment")} value={summary?.name || ""} onChange={(e) => { setExperiment(e.target.value); setSelected(""); setPicked([]); }}>{view.experiments.map((n) => <option key={n}>{n}</option>)}</select>}
        <button type="button" className="btn" onClick={() => setBuilding(true)}>{t("rv_build")}</button>
        {summary && <select className="field" style={{ width: "auto" }} aria-label={t("rv_warn_when")} value={precision} onChange={(e) => setPrecision(e.target.value)}><option value="">{t("rv_warn_balance")}</option>{[0.5, 0.6, 0.7].map((v) => <option key={v} value={v}>{t("rv_warn_right", { n: v * 100 })}</option>)}</select>}
        {summary && <Busy className="btn btn-primary" busy={busy.compare} disabled={!view.systems.length} onClick={compare}>{t("rv_compare")}</Busy>}
      </>} />
      <ErrorBox error={error} />
      {view && !summary && <Empty>{t("rv_none")}</Empty>}
      {summary && (
        <>
          <div className="panel flex flex-wrap items-center gap-x-8 gap-y-3">
            <KV items={[[t("rv_part_train"), part(summary.parts.train)], [t("rv_part_valid"), part(summary.parts.valid)], [t("rv_part_test"), part(summary.parts.test)]]} />
            <KV items={[[t("rv_read"), pct(summary.with_changes_read / Math.max(1, summary.deliveries), lang)], [t("rv_made"), <Rel key="m" ts={summary.made} />], [t("rv_answers"), serving?.system || t("rv_nobody")]]} />
            {serving?.system && <Check checked={!!serving.enabled} onChange={(on) => serve(on ? serving.system : "", on)}>{t("rv_notes_on")}</Check>}
          </div>
          {view.in_use?.answers > 0 && <p className="help">{t("rv_in_use", { answers: num(view.in_use.answers, 0, lang), reviewed: num(view.in_use.reviewed, 0, lang), warned: num(view.in_use.warned || 0, 0, lang), right: num(view.in_use.right || 0, 0, lang) })}</p>}
          <Section id="rv-systems" title={t("rv_systems")}>
            <Systems view={view} picked={picked} setPicked={setPicked} selected={selected} setSelected={setSelected} onServe={serve} onForget={forget} busy={busy} />
          </Section>
          {measured && <Section id="rv-detail" title={selected}><Detail system={measured} lang={lang} t={t} /></Section>}
          <Work view={view} picked={picked} run={run} busy={busy} done={done} />
          <Cases experiment={summary.name} system={selected} onOpen={setOpen} />
        </>
      )}
      {open && <CaseDrawer experiment={summary.name} id={open} onClose={() => setOpen("")} />}
      {building && <BuildDialog onClose={() => setBuilding(false)} onBuild={build} busy={busy.build} defaults={{ board: view?.places?.board || settings?.values?.["reviews.board"] || "", repos: (view?.places?.repos || []).join("; ") }} />}
    </div>
  );
}
