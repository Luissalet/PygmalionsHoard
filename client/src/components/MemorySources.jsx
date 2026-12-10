import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { FamilyText } from "./family.jsx";
import { Busy, Field } from "./ui.jsx";

const UNAVAILABLE = new Set(["hub_down", "app_down", "app_missing"]);

export default function MemorySources({ onAdd, sources }) {
  const { t, lang } = useApp();
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState(null);
  const [busy, setBusy] = useState(false);

  const search = async () => {
    setBusy(true);
    setAnswer(null);
    try {
      setAnswer(await api.call("dataset_memory_search", { query: query.trim() }));
    } catch {
      setAnswer({ ok: false });
    } finally {
      setBusy(false);
    }
  };

  return (
    <details className="panel space-y-3">
      <summary>{t("memory_search")}</summary>
      <div className="flex flex-wrap items-end gap-2">
        <Field label={t("search")} className="min-w-0 flex-1">
          <input className="field" value={query} onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => { if (event.key === "Enter" && !busy && query.trim()) { event.preventDefault(); search(); } }} />
        </Field>
        <Busy className="btn" busy={busy} disabled={!query.trim()} onClick={search}>{t("search")}</Busy>
      </div>
      {answer && !answer.ok && <p className="banner banner-danger" role="alert">
        {t(UNAVAILABLE.has(answer.reason) ? "memory_unavailable" : "memory_failed")}
      </p>}
      {answer?.ok && !answer.items.length && <p className="help" role="status">{t("memory_empty")}</p>}
      {answer?.items?.map((item) => {
        const key = JSON.stringify([item.uri, item.locator, item.snippet]);
        const text = JSON.stringify({ text: item.snippet });
        const added = sources.some((source) => source.label === item.uri && source.text === text);
        return (
          <div className="space-y-1 break-words" key={key}>
            <strong>{item.title || item.uri}</strong>
            <p className="help">{item.snippet}</p>
            <div className="flex flex-wrap items-center gap-2">
              <FamilyText text={item.uri} lang={lang} />
              <button type="button" className="btn btn-sm" disabled={added} onClick={() => onAdd({ type: "jsonl", label: item.uri, text })}>
                {t(added ? "memory_added_excerpt" : "memory_add_excerpt")}</button>
            </div>
          </div>
        );
      })}
    </details>
  );
}
