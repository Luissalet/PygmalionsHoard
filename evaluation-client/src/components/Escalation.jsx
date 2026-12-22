import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { Busy, Chip, ErrorBox, Field, Rel, Section, Spinner, useBusy, useLoad } from "./ui.jsx";
import { usePoll } from "./hooks.js";
import { num } from "../format.js";

const pct = (v, lang) => (v == null ? "—" : `${num(v * 100, 0, lang)} %`);

// Semantic-entropy studies: does the small model's disagreement with itself predict its errors, and where to escalate.
export default function EscalationPanel() {
  const { t, lang, version } = useApp();
  const models = useLoad(() => api.call("models_list", { enabled: true, limit: 200 }), [version]);
  const suites = useLoad(() => api.call("suites_list", {}), [version]);
  const list = useLoad(() => api.call("escalation_get", {}), [version]);
  const [form, setForm] = useState({ model: "", suite: "", k: 5, temperature: 0.8, limit: 20 });
  const [open, setOpen] = useState("");
  const [busy, run] = useBusy();
  const study = useLoad(() => (open ? api.call("escalation_get", { id: open }) : Promise.resolve(null)), [open, version]);
  const running = (list.data?.studies || []).some((s) => s.state === "running");
  usePoll(() => { list.reload(); if (open) study.reload(); }, 3000, running);

  const start = () => run("start", async () => {
    const res = await api.call("escalation_start", { model: form.model, suites: [form.suite], k: Number(form.k), temperature: Number(form.temperature), limit: Number(form.limit) });
    setOpen(res.id);
    list.reload();
  });
  const studies = list.data?.studies || [];
  const s = study.data;
  return (
    <Section title={t("esc_title")}>
      <div className="panel space-y-3">
        <p className="help">{t("esc_help")}</p>
        <div className="flex flex-wrap items-end gap-2">
          <Field label={t("esc_model")}>
            <select className="field" value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })}>
              <option value="">—</option>
              {(models.data?.models || []).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
          </Field>
          <Field label={t("esc_suite")}>
            <select className="field" value={form.suite} onChange={(e) => setForm({ ...form, suite: e.target.value })}>
              <option value="">—</option>
              {(suites.data?.suites || []).map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
            </select>
          </Field>
          <Field label={t("esc_k")}><input className="field" type="number" min={2} max={12} value={form.k} onChange={(e) => setForm({ ...form, k: e.target.value })} style={{ width: 70 }} /></Field>
          <Field label={t("esc_temperature")}><input className="field" type="number" step="0.1" min={0.1} max={1.5} value={form.temperature} onChange={(e) => setForm({ ...form, temperature: e.target.value })} style={{ width: 80 }} /></Field>
          <Field label={t("esc_limit")}><input className="field" type="number" min={2} max={200} value={form.limit} onChange={(e) => setForm({ ...form, limit: e.target.value })} style={{ width: 80 }} /></Field>
          <Busy className="btn btn-primary" busy={busy.start} disabled={!form.model || !form.suite} onClick={start}>{t("esc_start")}</Busy>
        </div>
        <ErrorBox error={busy.error || list.error} />
        {studies.length > 0 && (
          <ul className="space-y-1">
            {studies.map((x) => (
              <li key={x.id} className="flex flex-wrap items-center gap-2">
                <button type="button" className="btn btn-sm" onClick={() => setOpen(x.id)}>{x.model}</button>
                <Chip className={x.state === "done" ? "chip-ok" : x.state === "running" ? "chip-amber" : ""}>{t(`esc_state_${x.state}`)}</Chip>
                <span className="help">{t("esc_progress", { done: x.done, total: x.total })} · AUROC {x.summary?.auroc != null ? num(x.summary.auroc, 2, lang) : "—"} · <Rel ts={x.started} /></span>
              </li>
            ))}
          </ul>
        )}
        {open && study.loading && !s && <Spinner />}
        {s && (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <b>{s.model}</b><span className="help">k={s.k} · T={num(s.temperature, 1, lang)} · {t("esc_progress", { done: s.done, total: s.total })}</span>
              {s.error && <span className="banner banner-danger">{s.error}</span>}
              {s.state === "running" && <button type="button" className="btn btn-sm" onClick={() => api.call("escalation_get", { id: s.id, cancel: true }).then(study.reload)}>{t("esc_cancel")}</button>}
            </div>
            {s.summary && (
              <p>{t("esc_summary", { auroc: s.summary.auroc != null ? num(s.summary.auroc, 2, lang) : "—", acc: pct(s.summary.accuracy, lang), n: s.summary.cases })}
                {s.summary.suggested && <> {t("esc_suggested", { t: num(s.summary.suggested.threshold, 2, lang), up: pct(s.summary.suggested.escalated, lang), caught: pct(s.summary.suggested.caught, lang), kept: pct(s.summary.suggested.kept_accuracy, lang) })}</>}</p>
            )}
            {s.summary?.thresholds?.length > 0 && (
              <div className="panel scroll-x" style={{ padding: 0 }}>
                <table className="tbl">
                  <thead><tr><th>{t("esc_threshold")}</th><th>{t("esc_escalated")}</th><th>{t("esc_caught")}</th><th>{t("esc_kept")}</th></tr></thead>
                  <tbody>{s.summary.thresholds.map((r) => (
                    <tr key={r.threshold}><td className="num">{num(r.threshold, 2, lang)}</td><td className="num">{pct(r.escalated, lang)}</td><td className="num">{pct(r.caught, lang)}</td><td className="num">{pct(r.kept_accuracy, lang)}</td></tr>
                  ))}</tbody>
                </table>
              </div>
            )}
            <details>
              <summary className="help">{t("esc_cases", { n: (s.cases || []).length })}</summary>
              <table className="tbl mt-1">
                <thead><tr><th>{t("esc_case")}</th><th>{t("esc_passed")}</th><th>{t("esc_signal")}</th><th>{t("esc_groups")}</th></tr></thead>
                <tbody>{(s.cases || []).map((c) => (
                  <tr key={c.case}><td style={{ overflowWrap: "anywhere" }}>{c.title}</td><td>{c.passed == null ? "—" : c.passed ? "✓" : "✗"}</td><td className="num">{c.signal == null ? "—" : num(c.signal, 2, lang)}</td><td className="num">{c.groups ?? "—"}</td></tr>
                ))}</tbody>
              </table>
            </details>
          </div>
        )}
      </div>
    </Section>
  );
}
