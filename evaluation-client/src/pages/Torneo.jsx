import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { Busy, Chip, Empty, ErrorBox, Field, Icon, ICONS, Section, Spinner, useBusy, useLoad } from "../components/ui.jsx";
import { usePoll } from "../components/hooks.js";
import { num } from "../format.js";

const MARK = { win: "▲", tie: "=", loss: "▼" };
const OUTCOME_CHIP = { won: "chip-ok", lost: "chip-danger", not_won: "chip-amber", running: "chip-accent", not_started: "" };
const short = (task) => (task.includes("__") ? task.split("__")[1] : task);
const proper = (name) => name.charAt(0).toUpperCase() + name.slice(1);
const fileUrl = (fmt, lang, download) => `/evaluation/api/tournament/report.${fmt}?lang=${lang}${download ? "&download=true" : ""}`;

function Score({ v }) {
  if (!v.n) return <td className="r">—</td>;
  const color = v.result === "loss" ? "var(--danger)" : v.result === "win" ? "var(--ok)" : undefined;
  return <td className="r num" style={{ whiteSpace: "nowrap", color, fontWeight: v.result === "loss" ? 700 : undefined }}>{v.focus}–{v.rival} {MARK[v.result]}</td>;
}

// ------------------------------------------------------------------ setup: the duels, one per line
function Setup({ onDone }) {
  const { t, changed, notify } = useApp();
  const settings = useLoad(() => api.call("settings_get", {}), []);
  const [form, setForm] = useState(null);
  const [busy, run] = useBusy();
  const values = settings.data?.values;
  if (settings.error) return <ErrorBox error={settings.error} />;
  if (!values) return <Spinner />;
  const now = form || { duels: (values["tournament.duels"] || []).join("\n"), rivals: (values["tournament.rival_jobs"] || []).join("\n"),
    focus: values["tournament.focus"] || "", wins: values["tournament.wins_needed"] };
  const set = (k) => (e) => setForm({ ...now, [k]: e.target.value });
  const lines = (text) => text.split("\n").map((x) => x.trim()).filter(Boolean);
  const save = () => run("save", async () => {
    await api.call("settings_set", { values: { "tournament.duels": lines(now.duels), "tournament.rival_jobs": lines(now.rivals), "tournament.focus": now.focus.trim(),
      "tournament.wins_needed": Number(now.wins) || 2 }, merge: true });
    notify(t("saved"));
    changed();
    onDone();
  });
  return (
    <Section title={t("tn_setup")}>
      <div className="panel grid gap-3 md:grid-cols-2">
        <Field label={t("tn_set_duels")} hint={t("tn_set_duels_hint")}><textarea className="field mono" rows={8} value={now.duels} onChange={set("duels")} placeholder="L1d1 = rival | v1" /></Field>
        <div className="space-y-3">
          <Field label={t("tn_set_rivals")} hint={t("tn_set_rivals_hint")}><textarea className="field mono" rows={3} value={now.rivals} onChange={set("rivals")} /></Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label={t("tn_set_focus")}><input className="field" value={now.focus} onChange={set("focus")} /></Field>
            <Field label={t("tn_set_wins")}><input className="field" type="number" min="1" max="10" value={now.wins} onChange={set("wins")} /></Field>
          </div>
          <Busy className="btn btn-primary" busy={busy.save} onClick={save}>{t("save")}</Busy>
        </div>
      </div>
    </Section>
  );
}

// ------------------------------------------------------------------ one duel, task by task
function DuelDetail({ id, onClose }) {
  const { t, lang, version } = useApp();
  const { data, error } = useLoad(() => api.call("tournament_duel", { duel: id }), [id, version]);
  const [only, setOnly] = useState(true);
  const rows = (data?.tasks || []).filter((x) => !only || (x.focus && x.rival && x.focus.passed !== x.rival.passed));
  const side = (s) => (!s ? <td className="help">{t("tn_pending")}</td> : (
    <td title={s.trial_dir}><Chip className={s.passed ? "chip-ok" : "chip-danger"}>{t(s.passed ? "ab_out_pass" : "ab_out_fail")}</Chip> <span className="help num">{s.agent_s == null ? "" : `${num(s.agent_s / 60, 1, lang)} min`}</span></td>
  ));
  return (
    <div className="panel space-y-3" aria-live="polite">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="mr-auto">{id}{data ? ` · ${data.duel.rival}` : ""}</h2>
        <label className="flex items-center gap-2"><input type="checkbox" checked={only} onChange={() => setOnly(!only)} />{t("tn_only_diff")}</label>
        <button type="button" className="btn btn-sm" onClick={onClose}><Icon d={ICONS.close} size={14} />{t("close")}</button>
      </div>
      <ErrorBox error={error} />
      {!data && !error && <Spinner />}
      {data && !rows.length && <Empty>{t("tn_no_diff")}</Empty>}
      {rows.length > 0 && (
        <div className="scroll-x">
          <table className="tbl">
            <thead><tr><th>{t("case")}</th><th>{proper(data.focus)}</th><th>{data.duel.rival}</th></tr></thead>
            <tbody>{rows.map((x) => <tr key={`${x.benchmark}/${x.task}`}><td style={{ overflowWrap: "anywhere" }}>{short(x.task)}<div className="help">{x.benchmark}</div></td>{side(x.focus)}{side(x.rival)}</tr>)}</tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function Grid({ data }) {
  const { t } = useApp();
  const { rows, tasks } = data.grid;
  const square = (mark, focus) => ({ display: "block", width: 13, height: 13, margin: "1px 1.5px", borderRadius: 3, boxSizing: "border-box",
    background: mark ? (focus ? "var(--accent)" : "var(--muted)") : "transparent", border: `1.5px solid ${focus ? "var(--accent)" : "var(--muted)"}`, opacity: !mark && !focus ? 0.55 : 1 });
  return (
    <Section title={t("tn_grid")}>
      <div className="panel scroll-x">
        <table style={{ borderCollapse: "separate", borderSpacing: 0 }}>
          <thead><tr><th />{data.benchmarks.map((b) => <React.Fragment key={b.id}><th className="help" style={{ textAlign: "left" }} colSpan={b.tasks}>{b.title}</th><th style={{ minWidth: 16 }} /></React.Fragment>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={`${r.name}/${r.duel}`}>
                <th scope="row" style={{ textAlign: "left", whiteSpace: "nowrap", paddingRight: 14, fontSize: 13 }}>{r.focus ? `${proper(r.name)} · ${r.duel}` : r.name}</th>
                {data.benchmarks.map((b) => (
                  <React.Fragment key={b.id}>
                    {tasks.filter((x) => x.benchmark === b.id).map((x) => {
                      const mark = x.marks[i];
                      const label = `${short(x.task)}: ${t(mark ? "ab_out_pass" : "ab_out_fail")}`;
                      return <td key={x.task} style={{ padding: 0 }}>{mark == null ? null : <span role="img" aria-label={label} title={label} style={square(mark, r.focus)} />}</td>;
                    })}
                    <td />
                  </React.Fragment>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="help">{t("tn_grid_legend")} {data.report.never}</p>
    </Section>
  );
}

function Notes({ data }) {
  const { t, changed, notify, confirm } = useApp();
  const empty = { text: "", duel: "", tasks: "", exclude: false };
  const [form, setForm] = useState(null);
  const [busy, run] = useBusy();
  const save = () => run("save", async () => {
    await api.call("tournament_note", { text: form.text, duel: form.duel, tasks: form.tasks.split(/[\s,]+/).filter(Boolean), exclude: form.exclude });
    setForm(null);
    notify(t("saved"));
    changed();
  });
  const remove = (n) => run(n.id, async () => {
    if (!(await confirm({ title: t("tn_note_remove"), message: n.text, confirmLabel: t("tn_note_remove") }))) return;
    await api.call("tournament_note_remove", { id: n.id, confirm: true });
    changed();
  });
  return (
    <Section title={t("tn_notes")} count={data.notes.length || undefined}>
      <div className="panel space-y-2">
        {!data.notes.length && !form && <div className="help">{t("tn_notes_none")}</div>}
        {data.notes.map((n) => (
          <div key={n.id} className="flex flex-wrap items-start gap-2">
            <div className="min-w-0 mr-auto" style={{ flex: "1 1 240px", overflowWrap: "anywhere" }}>{n.duel && <b>{n.duel}: </b>}{n.text}
              {n.tasks.length > 0 && <div className="help">{n.tasks.map(short).join(", ")}{n.exclude ? ` · ${t("tn_note_excluded")}` : ""}</div>}</div>
            <Busy className="btn btn-sm" busy={busy[n.id]} onClick={() => remove(n)}>{t("tn_note_remove")}</Busy>
          </div>
        ))}
        {form ? (
          <div className="space-y-2">
            <Field label={t("tn_note_text")}><textarea className="field" rows={2} value={form.text} onChange={(e) => setForm({ ...form, text: e.target.value })} /></Field>
            <div className="grid gap-3 md:grid-cols-2">
              <Field label={t("tn_duel")}><select className="field" value={form.duel} onChange={(e) => setForm({ ...form, duel: e.target.value })}><option value="">{t("tn_note_all")}</option>{data.duels.map((d) => <option key={d.id} value={d.id}>{d.id} · {d.rival}</option>)}</select></Field>
              <Field label={t("tn_note_tasks")} hint={t("tn_note_tasks_hint")}><input className="field mono" value={form.tasks} onChange={(e) => setForm({ ...form, tasks: e.target.value })} /></Field>
            </div>
            <label className="flex items-start gap-2"><input type="checkbox" checked={form.exclude} onChange={() => setForm({ ...form, exclude: !form.exclude })} style={{ marginTop: 4 }} />{t("tn_note_exclude")}</label>
            <div className="flex gap-2"><Busy className="btn btn-primary" busy={busy.save} disabled={form.text.trim().length < 3} onClick={save}>{t("save")}</Busy><button type="button" className="btn" onClick={() => setForm(null)}>{t("cancel")}</button></div>
          </div>
        ) : <button type="button" className="btn btn-sm" onClick={() => setForm(empty)}>{t("tn_note_add")}</button>}
      </div>
    </Section>
  );
}

export default function Torneo() {
  const { t, lang, version } = useApp();
  const { data, error, loading, reload } = useLoad(() => api.call("tournament_table", { lang, grid: true }), [lang, version]);
  const [pick, setPick] = useState("");
  const [setup, setSetup] = useState(false);
  usePoll(reload, 60000, data?.state === "running");
  const unset = error?.key === "tn_no_duels";
  const head = (
    <div className="flex flex-wrap items-center gap-2">
      <h1 className="mr-auto">{t("nav_tournament")}</h1>
      {data && <a className="btn btn-primary" href={fileUrl("html", lang)} target="_blank" rel="noreferrer">{t("tn_open_report")}</a>}
      {data && ["html", "png", "md", "csv"].map((f) => <a key={f} className="btn btn-sm" href={fileUrl(f, lang, true)} download aria-label={t("tn_download", { format: f.toUpperCase() })}>{f.toUpperCase()}</a>)}
      <button type="button" className="btn btn-sm" aria-expanded={setup} onClick={() => setSetup(!setup)}>{t("tn_setup")}</button>
    </div>
  );
  if (!data) return <div className="space-y-4">{head}{unset ? <p className="help">{t("tn_empty")}</p> : <ErrorBox error={error} />}{loading && !error && <Spinner />}{(setup || unset) && <Setup onDone={() => setSetup(false)} />}</div>;
  const r = data.report;
  return (
    <div className="space-y-5">
      {head}
      {setup && <Setup onDone={() => setSetup(false)} />}
      {data.unreadable_lines.map((line) => <div key={line} className="banner banner-warn">{t("ab_bad_line")}: <span className="mono">{line}</span></div>)}
      <div className="panel space-y-1" aria-live="polite">
        <h2 style={{ textWrap: "balance" }}>{r.headline}</h2>
        <p>{r.subtitle} {r.tail}</p>
        <div className="flex flex-wrap gap-2">{data.standings.map((s) => <Chip key={s.rival} className={s.eliminated ? "chip-ok" : ""}>{s.rival}: {s.eliminated ? t("tn_out") : `${s.streak}/${s.wins_needed}`}</Chip>)}</div>
        <p className="help">{t("tn_streak_help")}</p>
      </div>
      <Section title={t("tn_all")}>
        <div className="panel scroll-x" style={{ padding: 0 }}>
          <table className="tbl">
            <thead><tr><th>{t("tn_harness")}</th>{data.benchmarks.map((b) => <th key={b.id} className="r">{b.title}</th>)}<th className="r">{t("tn_total")}</th><th className="r">{t("ab_ci")}</th><th className="r">{t("ab_agent_time")}</th><th className="r">{t("hb_tokens_out")}</th></tr></thead>
            <tbody>
              {data.harnesses.map((h) => {
                const c = h.cells.total;
                return (
                  <tr key={h.name}>
                    <td><b style={{ color: h.focus ? "var(--accent)" : undefined }}>{h.focus ? proper(h.name) : h.name}</b>{h.focus && <div className="help">{t("tn_pass", { duel: h.duel })}{h.spread ? ` · ${t("tn_spread", { low: h.spread[0], high: h.spread[1], n: h.passes.filter((p) => p.complete).length })}` : ""}</div>}</td>
                    {data.benchmarks.map((b) => <td key={b.id} className="r num">{h.cells[b.id].passed}/{h.cells[b.id].n}</td>)}
                    <td className="r num"><b>{c.passed}/{c.n}</b></td>
                    <td className="r num">{Math.round(c.ci[0] * 100)}–{Math.round(c.ci[1] * 100)} %</td>
                    <td className="r num">{c.agent_s_mean == null ? "—" : `${num(c.agent_s_mean / 60, 1, lang)} min`}</td>
                    <td className="r num">{c.tokens_out_mean == null ? "—" : num(c.tokens_out_mean, 0, lang)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Section>
      <Section title={t("tn_duels")} count={data.duels.length}>
        <div className="panel scroll-x" style={{ padding: 0 }}>
          <table className="tbl">
            <thead><tr><th>{t("tn_duel")}</th><th>{t("tn_result")}</th>{data.benchmarks.map((b) => <th key={b.id} className="r">{b.title}</th>)}<th className="r">{t("tn_total")}</th><th className="r">p</th><th className="r">{t("tn_time_ratio")}</th></tr></thead>
            <tbody>
              {data.duels.map((d) => (
                <tr key={d.id}>
                  <td><button type="button" className="btn-link" aria-expanded={pick === d.id} onClick={() => setPick(pick === d.id ? "" : d.id)}>{d.id} · {d.rival}</button><div className="help">{[d.label, Object.keys(d.builds.focus).join(" + ")].filter(Boolean).join(" · ")}</div></td>
                  <td><Chip className={OUTCOME_CHIP[d.outcome]}>{t(`tn_o_${d.outcome}`)}</Chip>{!d.complete && d.total.n > 0 && <div className="help num">{d.total.n}/{d.total.n + d.pending.focus + d.pending.rival}</div>}</td>
                  {d.benchmarks.map((b) => <Score key={b.benchmark} v={b} />)}
                  <Score v={d.total} />
                  <td className="r num">{!d.total.n ? "—" : d.total.p < 0.001 ? `<${num(0.001, 3, lang)}` : num(d.total.p, 3, lang)}</td>
                  <td className="r num">{d.time_ratio ? `×${num(d.time_ratio, 1, lang)}` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="help">{t("tn_duels_legend", { focus: proper(data.focus) })}</p>
      </Section>
      {pick && <DuelDetail key={pick} id={pick} onClose={() => setPick("")} />}
      <Grid data={data} />
      <Notes data={data} />
      <Section title={t("tn_method")}><ul className="panel space-y-1" style={{ listStyle: "disc", paddingLeft: 34 }}>{[...r.method, ...r.notes.slice(data.notes.length)].map((m) => <li key={m}>{m}</li>)}</ul></Section>
    </div>
  );
}
