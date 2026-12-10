import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { FamilyText } from "../../../client/src/components/family.jsx";
import { Busy, Field, Spinner } from "./ui.jsx";

export default function RunReport({ runId }) {
  const { t, lang } = useApp();
  const [targets, setTargets] = useState(null);
  const [project, setProject] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [report, setReport] = useState(null);

  const lookup = async () => {
    setLoading(true);
    try {
      setTargets(await api.call("run_report_targets", { run: runId }));
    } catch {
      setTargets({ ok: false });
    } finally {
      setLoading(false);
    }
  };

  const save = async () => {
    setSaving(true);
    setReport(null);
    try {
      const result = await api.call("run_report_save", { run: runId, project, lang });
      setReport(result);
    } catch {
      setReport({ ok: false });
    } finally {
      setSaving(false);
    }
  };

  const reports = new Set(targets?.reports || []);
  if (report?.ok) reports.add(report.result.uri);
  return (
    <details className="space-y-2" onToggle={(event) => {
      if (event.currentTarget.open && !targets && !loading) lookup();
    }}>
      <summary>{t("run_report")}</summary>
      {loading && <Spinner />}
      {targets && !targets.ok && (
        <div className="flex flex-wrap items-center gap-2">
          <p role="alert">{t("run_report_targets_fail")}</p>
          <Busy className="btn btn-sm" busy={loading} onClick={lookup}>{t("retry")}</Busy>
        </div>
      )}
      {targets?.ok && !targets.projects.length && <p className="help" role="status">{t("run_report_empty")}</p>}
      {targets?.ok && !!targets.projects.length && (
        <div className="flex flex-wrap items-end gap-2">
          <Field className="min-w-0 flex-1" label={t("run_report_project")}>
            <select className="field" value={project} onChange={(event) => setProject(event.target.value)} disabled={saving}>
              <option value="">—</option>
              {targets.projects.map((target) => <option key={target.id} value={target.id}>{target.name}</option>)}
            </select>
          </Field>
          <Busy className="btn btn-sm" busy={saving} disabled={!project} onClick={save}>{t("run_report")}</Busy>
        </div>
      )}
      {report && !report.ok && <p role="alert">{t("run_report_fail")}</p>}
      {report?.ok && <p role="status">{t(report.linked ? "run_report_saved" : "run_report_unlinked")}</p>}
      {[...reports].map((uri) => <div key={uri} className="break-words"><FamilyText text={uri} lang={lang} /></div>)}
    </details>
  );
}

