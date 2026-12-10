import React, { useState } from "react";
import { api } from "../api.js";
import { useApp } from "../context.js";
import { Busy, ErrorBox } from "./ui.jsx";

export default function RegressionSuite({ runId, runLabel, model, modelName }) {
  const { t, changed } = useApp();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(null);
  const [empty, setEmpty] = useState(false);

  const create = async () => {
    setPending(true);
    setError(null);
    setEmpty(false);
    try {
      const result = await api.call("run_regression_suite", {
        run: runId, model, name: t("regression_name", { name: modelName || runLabel }).slice(0, 120),
      });
      if (result.suite) {
        changed();
        window.location.hash = "#/pruebas/" + encodeURIComponent(result.suite.id);
      } else {
        setEmpty(true);
      }
    } catch (problem) {
      setError(problem);
    } finally {
      setPending(false);
    }
  };

  return (
    <div className="space-y-2">
      <Busy className="btn" busy={pending} onClick={create}>{t("regression_create")}</Busy>
      {empty && <p className="help" role="status">{t("regression_empty")}</p>}
      <ErrorBox error={error} />
    </div>
  );
}

