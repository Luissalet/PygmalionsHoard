import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { num } from "../format.js";
import { Busy, Check, Chip, Empty, ErrorBox, KV, PageHead, Rel, Section, useBusy, useLoad } from "../components/ui.jsx";

const pct = (v, lang) => (v == null ? "—" : `${num(v * 100, 0, lang)} %`);

// How often the right tool was among the first five, before and after.
function Change({ before, after, n, lang }) {
  if (after == null) return <span className="help">—</span>;
  return <span title={`n = ${num(n, 0, lang)}`}>{pct(before, lang)} → <strong>{pct(after, lang)}</strong></span>;
}

function Trainings({ rows, onUse, busy }) {
  const { t, lang } = useApp();
  if (!rows.length) return <Empty>{t("rt_no_trainings")}</Empty>;
  const change = (r, part) => <Change before={r.before?.[part]?.at_5} after={r.after?.[part]?.at_5} n={r.after?.[part]?.n} lang={lang} />;
  return (
    <div className="panel rv-scroll">
      <table className="rv-table">
        <thead>
          <tr>
            <th>{t("rt_when")}</th>
            <th className="r" title={t("rt_yours_hint")}>{t("rt_yours")}</th>
            <th className="r" title={t("rt_written_hint")}>{t("rt_written")}</th>
            <th className="r" title={t("rt_talk_hint")}>{t("rt_talk")}</th>
            <th className="r">{t("rt_learned")}</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <td title={r.name}><Rel ts={r.made} /> {r.in_use && <Chip className="chip-ok">{t("rt_in_use")}</Chip>}{!r.better && <Chip>{t("rt_no_better")}</Chip>}</td>
              <td className="r num">{change(r, "asked")}</td>
              <td className="r num">{change(r, "written")}</td>
              <td className="r num">{pct(r.talk?.read, lang)}</td>
              <td className="r num">{t("rt_learned_of", { asked: num(r.learned?.asked || 0, 0, lang), written: num(r.learned?.written || 0, 0, lang) })}</td>
              <td className="r">{!r.in_use && r.better && <Busy className="btn btn-sm" busy={busy[`use-${r.name}`]} onClick={() => onUse(r.name)}>{t("rt_use")}</Busy>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Herramientas() {
  const { t, lang, notify, changed, version } = useApp();
  const [busy, run] = useBusy();
  const [use, setUse] = useState(true);
  const [write, setWrite] = useState(true);
  const { data: view, error, reload } = useLoad(() => api.call("router_view", {}), [version]);
  const train = () => run("train", async () => {
    const answer = await api.call("router_train", { use, write: write ? 200 : 0 });
    notify(t("job_started", { id: answer.job.id }));
    changed();
  });
  const put = (name) => run(`use-${name}`, async () => { await api.call("router_use", { training: name }); notify(t("rt_placed")); reload(); });
  const ready = !!view?.folder;
  return (
    <div className="space-y-6">
      <PageHead title={t("rt_title")} actions={<>
        {view?.can_go_back && view.in_use.training && <Busy className="btn" busy={busy["use-before"]} onClick={() => put("before")}>{t("rt_back")}</Busy>}
        <Busy className="btn btn-primary" busy={busy.train} disabled={!ready} onClick={train}>{t(view && !view.has_model ? "rt_train_first" : "rt_train")}</Busy>
      </>} />
      <ErrorBox error={error} />
      {view && !ready && <Empty>{t("rt_none")}</Empty>}
      {ready && (
        <div className="panel flex flex-wrap items-center gap-x-8 gap-y-3">
          <KV items={[[t("rt_model"), view.in_use.id || t("rt_nobody")], [t("rt_tools"), num(view.tools, 0, lang)], [t("rt_asked"), num(view.asked, 0, lang)]]} />
          <div className="flex flex-col items-start gap-2">
            <Check checked={use} onChange={setUse}>{t("rt_use_if_better")}</Check>
            <Check checked={write} onChange={setWrite}>{t("rt_write")}</Check>
          </div>
        </div>
      )}
      {view && <Section id="rt-trainings" title={t("rt_trainings")}><Trainings rows={view.trainings} onUse={put} busy={busy} /></Section>}
    </div>
  );
}
