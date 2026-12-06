"use client";
import { useEffect, useState } from "react";
import { CloudDownload, Link2, Search, Sparkles, Wand2 } from "lucide-react";
import { json, root, waitJob, Row } from "./client";
import { Tip } from "./guide";

type Run = (fn: () => Promise<any>, update?: boolean) => Promise<void>;

/** Import a training dataset from Hugging Face or a direct HTTPS link. */
export function DatasetImport({
  mid,
  busy,
  run,
}: {
  mid: string;
  busy: boolean;
  run: Run;
}) {
  const [mode, setMode] = useState<"huggingface" | "url">("huggingface");
  const [dataset, setDataset] = useState("");
  const [info, setInfo] = useState<Row | null>(null);
  const [choice, setChoice] = useState("");
  const [maxRows, setMaxRows] = useState(20000);
  const [url, setUrl] = useState("");

  useEffect(() => {
    setInfo(null);
    setChoice("");
  }, [dataset]);

  const lookUp = () =>
    run(async () => {
      const found = await json(
        root + "/imports/huggingface?dataset=" + encodeURIComponent(dataset),
      );
      setInfo(found);
      setChoice(
        found.file
          ? "file:" + found.file
          : found.files?.[0]
            ? "file:" + found.files[0]
            : found.splits?.[0]
              ? `split:${found.splits[0].config}/${found.splits[0].split}`
              : "",
      );
      return undefined;
    });

  const start = () =>
    run(async () => {
      let body: Row;
      if (mode === "url") body = { provider: "url", url };
      else {
        body = { provider: "huggingface", dataset };
        if (choice.startsWith("file:")) body.file = choice.slice(5);
        if (choice.startsWith("split:")) {
          const [config, split] = choice.slice(6).split("/");
          Object.assign(body, { config, split, max_rows: maxRows });
        }
      }
      const queued = await json(
        root + "/models/" + mid + "/imports",
        "POST",
        body,
      );
      const fetched = await waitJob(queued.job);
      const res = fetched.result || {};
      if (res.job && !res.duplicate) await waitJob(res.job);
      return res.duplicate
        ? `${res.name} is already in this model.`
        : `Imported ${res.name} (${Math.ceil((res.size || 0) / 1024)} KB) and converted it.`;
    }, true);

  return (
    <div className="panel pad importbox">
      <div className="row between">
        <h2>
          Import a dataset{" "}
          <Tip text="Pull a training dataset straight from Hugging Face or any HTTPS link to a JSONL, JSON, CSV or TSV file. It's downloaded on the server and converted like an upload." />
        </h2>
        <div className="tabs compact">
          <button
            className={mode === "huggingface" ? "sel" : ""}
            onClick={() => setMode("huggingface")}
          >
            <CloudDownload size={14} /> Hugging Face
          </button>
          <button
            className={mode === "url" ? "sel" : ""}
            onClick={() => setMode("url")}
          >
            <Link2 size={14} /> Link
          </button>
        </div>
      </div>
      {mode === "huggingface" ? (
        <>
          <div className="inputrow">
            <input
              aria-label="Hugging Face dataset"
              placeholder="owner/dataset or https://huggingface.co/datasets/…"
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && dataset && lookUp()}
            />
            <button
              className="outline"
              disabled={busy || !dataset.trim()}
              onClick={lookUp}
            >
              <Search size={14} /> Look up
            </button>
          </div>
          {info && (
            <div className="importinfo">
              <small className="muted">
                {info.dataset}
                {info.license ? ` · license: ${info.license}` : ""}
                {info.gated ? " · gated (needs HF_TOKEN on the server)" : ""}
              </small>
              {!info.files?.length && !info.splits?.length ? (
                <p className="muted">
                  No importable files or viewer splits found. Datasets stored
                  only as Parquet need the dataset viewer to be enabled.
                </p>
              ) : (
                <div className="inputrow">
                  <label>
                    What to import
                    <select
                      value={choice}
                      onChange={(e) => setChoice(e.target.value)}
                    >
                      {info.files?.map((f: string) => (
                        <option key={f} value={"file:" + f}>
                          File: {f}
                        </option>
                      ))}
                      {info.splits?.map((s: Row) => (
                        <option
                          key={s.config + s.split}
                          value={`split:${s.config}/${s.split}`}
                        >
                          Rows: {s.config} / {s.split}
                        </option>
                      ))}
                    </select>
                  </label>
                  {choice.startsWith("split:") && (
                    <label>
                      Max rows
                      <input
                        type="number"
                        min={1}
                        max={200000}
                        value={maxRows}
                        onChange={(e) => setMaxRows(Number(e.target.value))}
                      />
                    </label>
                  )}
                </div>
              )}
            </div>
          )}
        </>
      ) : (
        <div className="inputrow">
          <input
            aria-label="Dataset link"
            placeholder="https://…/dataset.csv (JSONL, JSON, CSV or TSV)"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
          />
        </div>
      )}
      <div className="actions">
        <button
          className="primary"
          disabled={
            busy ||
            (mode === "url" ? !url.startsWith("https://") : !info || !choice)
          }
          onClick={start}
        >
          <CloudDownload size={14} /> Import and convert
        </button>
      </div>
    </div>
  );
}

const ROLE_HELP: Record<string, string> = {
  qa: "Each row is a question with its answer.",
  chat: "Each row is a conversation; every user turn and the reply that follows becomes an entry.",
  table: "Each row is a fact (a product, plan, fee…), titled by one column.",
};

/** Show how a dataset was understood and let a person correct the column roles. */
export function DatasetStructure({
  source,
  busy,
  run,
  deepseek,
}: {
  source: Row;
  busy: boolean;
  run: Run;
  deepseek: boolean;
}) {
  const [prof, setProf] = useState<Row | null>(null);
  const [map, setMap] = useState<Row>({ kind: "qa" });
  const [note, setNote] = useState("");

  useEffect(() => {
    setProf(null);
    setNote("");
    json(root + "/sources/" + source.id + "/structure")
      .then((p) => {
        setProf(p);
        setMap(p.mapping || { kind: "qa" });
      })
      .catch((e) => setNote(e.message));
  }, [source.id, source.rev]);

  if (!prof) return note ? <p className="muted">{note}</p> : null;
  const cols: string[] = prof.columns.map((c: Row) => c.name);
  const pick = (key: string, optional = true) => (
    <label>
      {key[0].toUpperCase() + key.slice(1)}
      <select
        value={map[key] || ""}
        onChange={(e) => setMap({ ...map, [key]: e.target.value || null })}
      >
        {optional && <option value="">(none)</option>}
        {cols.map((c) => (
          <option key={c}>{c}</option>
        ))}
      </select>
    </label>
  );
  const questions: string[] = map.question || [];

  return (
    <details open className="okfbox">
      <summary>
        Dataset structure · {prof.method}
        {typeof prof.confidence === "number"
          ? ` · ${Math.round(prof.confidence * 100)}% confident`
          : ""}{" "}
        <Tip text="Python reads the columns and decides which one is the question, the answer and the category. DeepSeek can suggest the roles when the columns are unusual, but it never writes knowledge: conversion always copies your data verbatim." />
      </summary>
      {prof.reason && <p className="muted">{prof.reason}</p>}
      {prof.llm_error && (
        <p className="muted">DeepSeek suggestion skipped: {prof.llm_error}</p>
      )}
      <div className="tablewrap">
        <table className="coltable">
          <thead>
            <tr>
              <th>Column</th>
              <th>Type</th>
              <th>Filled</th>
              <th>Avg length</th>
              <th>Unique</th>
              <th>Example</th>
            </tr>
          </thead>
          <tbody>
            {prof.columns.map((c: Row) => (
              <tr key={c.name}>
                <td>
                  <b>{c.name}</b>
                </td>
                <td>{c.type}</td>
                <td>{Math.round(c.fill * 100)}%</td>
                <td>{c.avg_len}</td>
                <td>{Math.round(c.distinct * 100)}%</td>
                <td className="ex">{c.example}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="inputrow">
        <label>
          Rows are
          <select
            value={map.kind}
            onChange={(e) => setMap({ kind: e.target.value })}
          >
            <option value="qa">Questions and answers</option>
            <option value="chat">Conversations</option>
            <option value="table">Facts (table rows)</option>
          </select>
        </label>
        {map.kind === "qa" && pick("answer", false)}
        {map.kind === "qa" && pick("context")}
        {map.kind === "chat" && pick("messages", false)}
        {map.kind === "table" && pick("title")}
        {pick("category")}
      </div>
      {map.kind === "qa" && (
        <fieldset className="checks">
          <legend>Question column(s)</legend>
          {cols
            .filter((c) => c !== map.answer)
            .map((c) => (
              <label key={c} className="check">
                <input
                  type="checkbox"
                  checked={questions.includes(c)}
                  onChange={(e) =>
                    setMap({
                      ...map,
                      question: e.target.checked
                        ? [...questions, c]
                        : questions.filter((q) => q !== c),
                    })
                  }
                />
                {c}
              </label>
            ))}
        </fieldset>
      )}
      <small className="muted">{ROLE_HELP[map.kind]}</small>
      <div className="actions">
        <button
          className="primary"
          disabled={busy}
          onClick={() =>
            run(async () => {
              const r = await json(
                root + "/sources/" + source.id + "/structure",
                "PUT",
                { mapping: map },
              );
              await waitJob(r.job);
              return "Mapping saved and the dataset converted again.";
            }, true)
          }
        >
          <Wand2 size={14} /> Apply mapping and convert
        </button>
        {deepseek && (
          <button
            className="outline"
            disabled={busy}
            title="DeepSeek sees the column profile and three sample rows, and only picks column roles"
            onClick={() =>
              run(async () => {
                const s = await json(
                  root + "/sources/" + source.id + "/structure/suggest",
                  "POST",
                );
                setMap(s.mapping);
                setProf({ ...prof, ...s });
                return "DeepSeek suggested a mapping. Review it, then apply.";
              })
            }
          >
            <Sparkles size={14} /> Suggest with DeepSeek
          </button>
        )}
        {prof.override && (
          <button
            className="outline"
            disabled={busy}
            onClick={() =>
              run(async () => {
                const r = await json(
                  root + "/sources/" + source.id + "/structure",
                  "PUT",
                  { mapping: null },
                );
                await waitJob(r.job);
                return "Back to automatic structure detection.";
              }, true)
            }
          >
            Reset to automatic
          </button>
        )}
      </div>
    </details>
  );
}
