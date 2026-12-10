import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import "./family.css";

const familyPath = "/api/family";

export function readFamilyRoute() {
  const [path, query = ""] = window.location.hash.replace(/^#\/?/, "").split("?");
  const [page = "", raw, extra] = path.split("/").filter(Boolean);
  let param = null;
  let invalid = !!extra;
  if (raw && !invalid) {
    try {
      param = decodeURIComponent(raw);
      invalid = /[/\\\u0000-\u001f\u007f]/.test(param) || param === "." || param === "..";
    } catch {
      invalid = true;
    }
  }
  return { page, param: invalid ? null : param, query: new URLSearchParams(query), invalid };
}

export function loadFamilyScripts() {
  for (const name of ["related", "uri-links"]) {
    const src = `${familyPath}/${name}.js`;
    if (document.querySelector(`script[src="${src}"]`)) continue;
    const script = document.createElement("script");
    script.type = "module";
    script.src = src;
    document.head.append(script);
  }
}

export function FamilyArrival({ id, title, t }) {
  const status = useRef(null);
  const message = useRef(null);
  message.current = t("family_arrived", { title });
  useEffect(() => {
    if (!id || id !== readFamilyRoute().param) return undefined;
    const announcement = status.current;
    const target = announcement.parentElement;
    const frame = requestAnimationFrame(() => {
      target.tabIndex = -1;
      target.dataset.hoardArrived = "";
      target.focus({ preventScroll: true });
      target.scrollIntoView({
        block: target.closest("[role=dialog]") ? "nearest" : "center",
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
      });
      announcement.textContent = message.current;
    });
    const timer = setTimeout(() => { delete target.dataset.hoardArrived; }, 4000);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
      delete target.dataset.hoardArrived;
    };
  }, [id]);
  return <>
    <span ref={status} className="sr-only" role="status" />
    <span data-family-related-for={id} />
  </>;
}

export function FamilyMissing({ t, href, onBack }) {
  return (
    <div className="space-y-2" role="status">
      <p>{t("family_missing")}</p>
      <a className="btn btn-sm" href={href} onClick={onBack}>{t("family_list")}</a>
    </div>
  );
}

export function isFamilyMissing(error) {
  return error?.status === 404;
}

export function FamilyRelated({ owner, kind, id, lang, t }) {
  const uri = `hoard://${owner}/${kind}/${encodeURIComponent(id)}`;
  const panel = useRef(null);
  const [count, setCount] = useState(0);
  const [jumpSlot, setJumpSlot] = useState(null);
  useEffect(() => {
    const element = panel.current;
    const update = () => setCount(element.shadowRoot?.querySelectorAll("a[data-uri]").length || 0);
    let opener;
    const open = (event) => {
      const link = event.composedPath().find((node) => node.dataset?.uri);
      if (!link || (event.type === "auxclick" && event.button !== 1)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      if (!window.hoardLinks) return;
      link.dataset.hoardUri = link.dataset.uri;
      if (link.dataset.locator) link.dataset.hoardLocator = link.dataset.locator;
      opener ||= window.hoardLinks.enhance(element, { lang, observe: false });
      opener.open(link, {
        tab: event.ctrlKey || event.metaKey || event.button === 1,
      });
    };
    setJumpSlot(document.querySelector(`[data-family-related-for="${CSS.escape(id)}"]`));
    element.addEventListener("hoard-related-state", update);
    element.addEventListener("click", open, true);
    element.addEventListener("auxclick", open, true);
    update();
    return () => {
      element.removeEventListener("hoard-related-state", update);
      element.removeEventListener("click", open, true);
      element.removeEventListener("auxclick", open, true);
      opener?.disconnect();
    };
  }, [id, lang, uri]);
  const jump = () => {
    const heading = panel.current.shadowRoot?.querySelector("button.head");
    heading?.focus();
    if (heading?.getAttribute("aria-expanded") === "false") heading.click();
  };
  return (
    <section className="family-related">
      {count > 0 && jumpSlot && createPortal(
        <button className="btn-link family-related-jump" type="button" onClick={jump}>{t("family_count", { count })}</button>,
        jumpSlot,
      )}
      <hoard-related key={uri} ref={panel} uri={uri} lang={lang} limit="6" />
    </section>
  );
}

export function FamilyCopy({ owner, kind, id, t }) {
  const [status, setStatus] = useState("");
  const uri = `hoard://${owner}/${kind}/${encodeURIComponent(id)}`;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(uri);
      setStatus("copied");
    } catch {
      setStatus("select");
    }
  };
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2">
      <button className="btn btn-sm" type="button" onClick={copy}>{t("family_copy")}</button>
      {status === "copied" && <span className="help" role="status">{t("family_copied")}</span>}
      {status === "select" && <input className="field" aria-label={t("family_address")} value={uri} readOnly onFocus={(event) => event.target.select()} />}
    </div>
  );
}

export function FamilyText({ text, lang }) {
  if (typeof text !== "string" || !text.includes("hoard://")) return text;
  return <hoard-links key={text} lang={lang} describe="false"><span>{text}</span></hoard-links>;
}
