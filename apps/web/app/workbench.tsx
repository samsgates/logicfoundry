"use client";
import { useEffect, useRef, useState } from "react";
import {
  Upload,
  FileText,
  Play,
  GitBranch,
  ArrowDownToLine,
  ArrowRight,
  RefreshCw,
  Clock3,
  AlertTriangle,
  Save,
  Sparkles,
  Trash2,
  Hammer,
} from "lucide-react";
import { json, root, waitJob, Row, Space } from "./client";
import { evaluateModel, EvaluationInput } from "./sdk";
import { Tip } from "./guide";
import { DatasetImport, DatasetStructure } from "./knowledge";
import LibraryGuide from "./library";

const DATASET_RE = /\.(jsonl|ndjson|json|csv|tsv)$/i;

type Props = {
  page: string;
  space: Space;
  user: Row;
  project: string;
  mid: string;
  go: (page: string) => void;
  toBuilder: (step: number) => void;
  refresh: () => Promise<Space>;
};
const pretty = (x: unknown) => JSON.stringify(x, null, 2);
const ROLES = [
  "author",
  "reviewer",
  "operator",
  "developer",
  "auditor",
  "admin",
];
const SUBTITLES: Record<string, string> = {
  Knowledge:
    "Add, import, correct and remove the documents and datasets your model learns from.",
  "Rules & review": "Edit the model's typed rules and approve revisions.",
  Evaluations: "Check that a build answers correctly before you deploy it.",
  Deployments: "Release a build to an environment, or roll back.",
  Operations:
    "Engine health, background jobs, access, API keys, connectors, and running models outside LogicFoundry.",
};
export default function Workbench({
  page,
  space,
  project,
  mid,
  go,
  toBuilder,
  refresh,
}: Props) {
  const [sources, SS] = useState<Row[]>([]),
    [draft, D] = useState<Row | null>(null),
    [raw, R] = useState(""),
    [out, O] = useState<unknown>(null),
    [err, E] = useState(""),
    [busy, B] = useState(false),
    [selected, F] = useState(""),
    [casejson, C] = useState("[]"),
    [bid, BI] = useState(""),
    [env, ENV] = useState("staging"),
    [tab, T] = useState(page === "Operations" ? "Health" : "Rules"),
    [goal, G] = useState(""),
    [facts, FA] = useState("{}"),
    [mode, M] = useState("inspect"),
    [envmodel, AM] = useState(""),
    [toolRaw, TR] = useState(
      '{"name":"get_portal_outage","project":"lab","effect":"read"}',
    ),
    [keyname, K] = useState(""),
    [why, W] = useState("Reviewed the source clauses and affected cases.");
  const [focusBlock, FB] = useState(""),
    [member, MB] = useState(""),
    [memberRole, MR] = useState("author"),
    [adminData, AD] = useState<Row[]>([]),
    [okfEdit, OE] = useState(""),
    [okfStatus, OS] = useState<Row | null>(null),
    [datasets, DS] = useState(false),
    [thinkStatus, TS] = useState<Row | null>(null);
  const blocks: Row[] = draft?.draft.blocks || [],
    activeBlock = blocks.find((v) => v.id === focusBlock) || blocks[0];
  const sourceRules: Row[] = (draft?.draft.rules || []).filter((v: Row) =>
    v.evidence_ids.includes(activeBlock?.id),
  );
  const builds = space.builds.filter((b) => b.model === mid),
    deploys = space.deployments.filter((v) => v.model === mid);
  const loadGeneration = useRef(0);
  const [loadingDraft, setLoadingDraft] = useState(true);
  async function reload() {
    const generation = ++loadGeneration.current;
    setLoadingDraft(true);
    try {
      const workspace = await refresh();
      if (!mid || generation !== loadGeneration.current) return;
      const [s, d] = await Promise.all([
        json(root + "/models/" + mid + "/sources"),
        json(root + "/models/" + mid + "/draft"),
      ]);
      if (generation !== loadGeneration.current) return;
      const available = workspace.builds.filter((build) => build.model === mid);
      BI((selected) =>
        available.some((build) => build.id === selected)
          ? selected
          : available[0]?.id || "",
      );
      SS(s);
      D(d);
      R(pretty(d.draft));
      C(pretty(d.draft.examples));
      G(Object.keys(d.draft.goals)[0] || "");
    } finally {
      if (generation === loadGeneration.current) setLoadingDraft(false);
    }
  }
  useEffect(() => {
    reload().catch((e) => E(e.message));
    if (page === "Operations")
      json(root + "/thinking/status")
        .then(TS)
        .catch(() => TS(null));
    if (page === "Knowledge") {
      json(root + "/okf/status")
        .then(OS)
        .catch(() => OS(null));
      // Servers that offer industry profiles also compile training datasets.
      json(root + "/domains")
        .then(() => DS(true))
        .catch(() => DS(false));
    }
    BI(builds[0]?.id || "");
    AM(deploys[0]?.id || "");
    return () => {
      loadGeneration.current += 1;
    };
  }, [mid, page]);
  async function run(fn: () => Promise<any>, update = false) {
    E("");
    O(null);
    B(true);
    try {
      const v = await fn();
      if (v !== undefined) O(v);
      if (update) await reload();
    } catch (e) {
      E((e as Error).message);
    } finally {
      B(false);
    }
  }
  const chosen = sources.find((s) => s.id === selected);
  useEffect(() => {
    if (chosen) OE(chosen.okf_markdown || "");
  }, [selected, sources]);
  const buildSelect = (
    <label>
      Build
      <select value={bid} onChange={(e) => BI(e.target.value)}>
        {builds.map((b) => (
          <option key={b.id} value={b.id}>
            {b.digest.slice(0, 12)} · {b.status}
          </option>
        ))}
      </select>
    </label>
  );
  const tabs = (names: string[]) => (
    <div className="tabs">
      {names.map((s) => (
        <button
          className={tab === s ? "sel" : ""}
          key={s}
          onClick={() => {
            T(s);
            O(null);
            E("");
          }}
        >
          {s}
        </button>
      ))}
    </div>
  );
  const upload = async (files: FileList | null) => {
    if (!files) return;
    await run(async () => {
      for (const f of Array.from(files)) {
        const fd = new FormData();
        fd.append("file", f);
        const u = await json(root + "/models/" + mid + "/sources", "POST", fd);
        if (u.job) await waitJob(u.job);
      }
      return "Conversion complete.";
    }, true);
  };
  const removeSource = (s: Row) => {
    if (
      !window.confirm(
        `Remove ${s.name} from this model? Its sections, rules and goals leave the draft. Deployed builds keep working until you rebuild.`,
      )
    )
      return;
    run(async () => {
      const r = await json(root + "/sources/" + s.id, "DELETE");
      F("");
      return `Removed ${s.name}. The draft now has ${r.blocks} evidence blocks. Recompile and build to publish the change.`;
    }, true);
  };
  const rebuild = () =>
    run(async () => {
      const c = await json(root + "/models/" + mid + "/compile", "POST", {});
      const b = await json(root + "/models/" + mid + "/quick-build", "POST", {
        auto_preview: true,
      });
      const done = await waitJob(b.id);
      const sc = done.scorecard || {};
      return (
        `Compiled ${c.report.concepts} concepts and ${c.report.rules} rules from ${c.report.sources_compiled} source${c.report.sources_compiled === 1 ? "" : "s"}` +
        (c.report.sources_replaced
          ? ` (${c.report.sources_replaced} older version replaced)`
          : "") +
        `. Built and published to ${b.preview_alias}` +
        (sc.overall_score !== undefined
          ? ` · quality ${sc.overall_score} (${sc.grade})`
          : "") +
        "."
      );
    }, true);
  const needsModel = page !== "Operations" && !mid;
  const ready = sources.filter((s) => s.status === "ready").length;
  return (
    <main className="workscroll">
      <section className="work">
        <div className="worktitle">
          <div>
            <h1>{page}</h1>
            <p>{SUBTITLES[page]}</p>
          </div>
          <button
            className="icon bordered"
            disabled={busy}
            title="Refresh"
            aria-label="Refresh"
            onClick={() => run(reload)}
          >
            <RefreshCw size={16} />
          </button>
        </div>
        {err && (
          <div className="alert" role="alert">
            {err}
          </div>
        )}
        {busy && <div className="working">Working…</div>}
        {out !== null && (
          <div className="panel pad">
            <div className="row">
              <h2>Result</h2>
              <button className="textlink" onClick={() => O(null)}>
                Dismiss
              </button>
            </div>
            <pre>{typeof out === "string" ? out : pretty(out)}</pre>
          </div>
        )}
        {needsModel && (
          <div className="panel pad emptystate">
            <h2>No model selected</h2>
            <p className="muted">
              Create a model first, or pick one with the model picker at the top
              of the screen.
            </p>
            <button className="primary" onClick={() => toBuilder(1)}>
              <Sparkles size={15} />
              Create a model
            </button>
          </div>
        )}

        {/* KNOWLEDGE: the single home for sources */}
        {page === "Knowledge" && mid && (
          <>
            <label
              className="drop"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                upload(e.dataTransfer.files);
              }}
            >
              <span className="tileicon">
                <Upload size={20} />
              </span>
              <b>Upload knowledge sources</b>
              <small>Drop files here or choose from your device</small>
              <small>
                Documents: PDF (digital and scanned) · DOC · DOCX · Markdown ·
                TXT
              </small>
              {datasets && (
                <small>
                  Training datasets: JSONL · NDJSON · JSON · CSV · TSV (question
                  and answer records)
                </small>
              )}
              <input
                type="file"
                disabled={busy || !mid}
                multiple
                accept={
                  ".pdf,.doc,.docx,.md,.txt" +
                  (datasets ? ",.jsonl,.ndjson,.json,.csv,.tsv" : "")
                }
                onChange={(e) => upload(e.target.files)}
              />
            </label>
            {datasets && <DatasetImport mid={mid} busy={busy} run={run} />}
            <div className="row between">
              <h2>
                Source library <em>{sources.length}</em>{" "}
                <Tip text="Click a source to see its evidence blocks and edit its OKF document." />
              </h2>
              <span
                className="pill"
                title="Which converter turns documents into OKF"
              >
                {okfStatus?.deepseek_configured
                  ? `OKF via ${okfStatus.model}`
                  : "Local OKF compiler"}
              </span>
            </div>
            <div className="panel">
              {sources.map((s) => {
                const ver = s.verification;
                const warns = ver?.fidelity_warnings?.length || 0;
                const ds = ver?.dataset;
                return (
                  <button
                    className={
                      "listrow " + (selected === s.id ? "active-row" : "")
                    }
                    key={s.id}
                    onClick={() => F(selected === s.id ? "" : s.id)}
                  >
                    <FileText size={18} />
                    <span>
                      <b>{s.name}</b>
                      <small>
                        {s.origin?.provider === "huggingface"
                          ? `Hugging Face: ${s.origin.dataset} · `
                          : s.origin?.provider === "url"
                            ? "Imported from link · "
                            : ""}
                        {s.version > 1 ? `v${s.version} · ` : ""}
                        {s.blocks?.length || 0} evidence blocks ·{" "}
                        {Math.ceil((s.size || 0) / 1024)} KB
                        {s.okf_provider ? ` · OKF (${s.okf_provider})` : ""}
                        {ds
                          ? ` · dataset: ${ds.records ?? 0} records → ${ds.sections ?? 0} sections` +
                            (ds.merged_paraphrases
                              ? `, ${ds.merged_paraphrases} paraphrases merged`
                              : "") +
                            (ds.heldout_questions
                              ? `, ${ds.heldout_questions} held out for testing`
                              : "")
                          : ver
                            ? ` · ${Math.round((ver.grounded_ratio || 0) * 100)}% anchored`
                            : ""}
                      </small>
                    </span>
                    <i>
                      {s.replaced_by
                        ? "replaced by newer version"
                        : ds?.conflicts
                          ? `${ds.conflicts} conflicting answer(s)`
                          : s.status === "okf_pending"
                            ? "OKF pending"
                            : warns > 0
                              ? `${warns} warning(s)`
                              : s.status}
                    </i>
                  </button>
                );
              })}
              {!sources.length && (
                <p className="pad muted">Upload a document to begin.</p>
              )}
            </div>
            {ready > 0 && (
              <div className="nextstep">
                <span>
                  {ready} source{ready === 1 ? " is" : "s are"} ready. After
                  adding, removing or correcting sources, recompile and build to
                  update the model.
                </span>
                <span className="actions">
                  <button
                    className="primary"
                    disabled={busy}
                    title="Compile every ready source, then build and publish the preview model"
                    onClick={rebuild}
                  >
                    <Hammer size={15} />
                    Recompile and build
                  </button>
                  <button className="outline" onClick={() => toBuilder(3)}>
                    Step by step
                    <ArrowRight size={15} />
                  </button>
                </span>
              </div>
            )}
            {chosen && (
              <div className="panel pad">
                <h2>{chosen.name}</h2>
                <div className="actions">
                  <a
                    className="outline"
                    href={root + "/sources/" + chosen.id + "/original"}
                    download={chosen.name}
                  >
                    <ArrowDownToLine size={14} />
                    Original
                  </a>
                  {chosen.okf_markdown && (
                    <a
                      className="outline"
                      href={root + "/sources/" + chosen.id + "/okf"}
                      download={chosen.name.replace(/\.[^.]+$/, "") + ".okf.md"}
                    >
                      <ArrowDownToLine size={14} />
                      OKF (.md)
                    </a>
                  )}
                  <button
                    className="outline"
                    disabled={busy}
                    title="Run the OKF conversion again for this source"
                    onClick={() =>
                      run(async () => {
                        const u = await json(
                          root + "/sources/" + chosen.id + "/convert-okf",
                          "POST",
                        );
                        if (u.job) await waitJob(u.job);
                        return "Source converted to OKF.";
                      }, true)
                    }
                  >
                    <RefreshCw size={14} />
                    {DATASET_RE.test(chosen.name)
                      ? "Convert again"
                      : chosen.okf_markdown
                        ? "Re-convert OKF"
                        : "Convert to OKF"}
                  </button>
                  <button
                    className="outline"
                    disabled={busy || chosen.status !== "ready"}
                    title="Add this source's rule candidates to the rule draft for manual editing in Rules & review"
                    onClick={() =>
                      run(async () => {
                        await json(
                          root + "/sources/" + chosen.id + "/apply",
                          "POST",
                        );
                        return "Candidates added to the model draft.";
                      }, true)
                    }
                  >
                    Apply candidates
                  </button>
                  <button
                    className="outline danger"
                    disabled={busy}
                    title="Remove this source and everything compiled from it"
                    onClick={() => removeSource(chosen)}
                  >
                    <Trash2 size={14} />
                    Remove from model
                  </button>
                </div>
                {chosen.origin && (
                  <small className="muted">
                    Imported{" "}
                    {chosen.origin.provider === "huggingface"
                      ? `from Hugging Face ${chosen.origin.dataset}` +
                        (chosen.origin.file
                          ? ` (${chosen.origin.file})`
                          : chosen.origin.split
                            ? ` (${chosen.origin.config}/${chosen.origin.split}, ${chosen.origin.rows} rows)`
                            : "")
                      : `from ${chosen.origin.url}`}
                  </small>
                )}
                {datasets && DATASET_RE.test(chosen.name) && (
                  <DatasetStructure
                    source={chosen}
                    busy={busy}
                    run={run}
                    deepseek={Boolean(okfStatus?.deepseek_configured)}
                  />
                )}
                {chosen.error && <div className="alert">{chosen.error}</div>}
                {chosen.okf_error && (
                  <div className="alert">
                    OKF conversion error: {chosen.okf_error}
                  </div>
                )}
                {chosen.verification?.fidelity_warnings?.length > 0 && (
                  <div className="warnbox">
                    <b>
                      <AlertTriangle size={14} /> Fidelity check warnings
                    </b>
                    {chosen.verification.fidelity_warnings.map(
                      (w: Row, i: number) => (
                        <small key={i}>
                          [{w.section_id}] {w.reason}
                        </small>
                      ),
                    )}
                  </div>
                )}
                {chosen.okf_markdown !== undefined && (
                  <details
                    open={!DATASET_RE.test(chosen.name)}
                    className="okfbox"
                  >
                    <summary>
                      OKF document
                      {chosen.okf_meta?.type
                        ? ` · ${chosen.okf_meta.type}`
                        : ""}
                      {chosen.okf_meta?.tags?.length
                        ? ` · ${chosen.okf_meta.tags.join(", ")}`
                        : ""}{" "}
                      <Tip text="The structured version of this document that the compiler reads. Fix extraction mistakes here, then save to re-verify." />
                    </summary>
                    <textarea
                      className="code tall"
                      aria-label="OKF Markdown editor"
                      value={okfEdit}
                      onChange={(e) => OE(e.target.value)}
                    />
                    <div className="actions">
                      <button
                        className="primary"
                        disabled={busy || !okfEdit.trim()}
                        onClick={() =>
                          run(async () => {
                            await json(
                              root + "/sources/" + chosen.id + "/okf",
                              "PUT",
                              { okf_markdown: okfEdit },
                            );
                            return "OKF saved and re-verified.";
                          }, true)
                        }
                      >
                        <Save size={14} />
                        Save OKF changes
                      </button>
                    </div>
                  </details>
                )}
                <details>
                  <summary>
                    Evidence blocks ({chosen.blocks?.length || 0})
                  </summary>
                  {chosen.blocks?.map((b: Row) => (
                    <div className="clause" key={b.id}>
                      <small>
                        {b.id}
                        {b.concept_type ? ` · ${b.concept_type}` : ""}
                        {b.tags?.length
                          ? ` · [${b.tags.join(", ")}]`
                          : ""} · {pretty(b.locator)}
                      </small>
                      {b.title && <p className="strong">{b.title}</p>}
                      <p>{b.text}</p>
                      {chosen.name.toLowerCase().endsWith(".pdf") && (
                        <details>
                          <summary>Original page region</summary>
                          <img
                            loading="lazy"
                            className="pageimg"
                            alt={"Original source, page " + b.locator.page}
                            src={
                              root +
                              "/sources/" +
                              chosen.id +
                              "/blocks/" +
                              encodeURIComponent(b.id) +
                              "/preview"
                            }
                          />
                        </details>
                      )}
                    </div>
                  ))}
                </details>
              </div>
            )}
          </>
        )}

        {/* RULES & REVIEW */}
        {page === "Rules & review" && mid && (
          <>
            {tabs(["Rules", "Review"])}
            {tab === "Rules" && draft && (
              <>
                <div className="stats">
                  {[
                    ["Goals", Object.keys(draft.draft.goals).length],
                    ["Rules", draft.draft.rules.length],
                    ["Evidence blocks", draft.draft.blocks.length],
                    ["Test cases", draft.draft.examples?.length || 0],
                  ].map(([label, n]) => (
                    <div key={label}>
                      <small>{label}</small>
                      <strong>{n}</strong>
                    </div>
                  ))}
                </div>
                <div className="panel pad">
                  <div className="row">
                    <h2>
                      Model definition{" "}
                      <Tip text="JSON with goals, typed rules, source blocks with their review disposition, and example test cases." />
                    </h2>
                    <i>Revision {draft.rev}</i>
                  </div>
                  <label>
                    Typed rules, source dispositions and examples
                    <textarea
                      className="code tall"
                      spellCheck={false}
                      value={raw}
                      onChange={(e) => R(e.target.value)}
                    />
                  </label>
                  <button
                    className="primary"
                    disabled={busy}
                    onClick={() =>
                      run(async () => {
                        await json(
                          root + "/models/" + mid + "/draft",
                          "PATCH",
                          { draft: JSON.parse(raw) },
                          { "If-Match": String(draft.rev) },
                        );
                        return "Draft saved.";
                      }, true)
                    }
                  >
                    Save draft
                  </button>
                </div>
              </>
            )}
            {tab === "Review" && draft && (
              <div className="panel pad">
                <h2>
                  Review revision {draft.rev}{" "}
                  <Tip text="Approved passages drive answers. Illustrative and reference passages are cited only. Excluded passages are ignored." />
                </h2>
                <p className="muted">
                  Set a disposition for each passage, then approve the revision
                  with a separate reviewer identity.
                </p>
                {draft.draft.blocks.map((b: Row) => (
                  <div className="clause" key={b.id}>
                    <small>{b.id}</small>
                    <p>{b.text}</p>
                    <select
                      aria-label={"Disposition " + b.id}
                      value={b.disposition}
                      onChange={(e) => {
                        const changed = structuredClone(draft);
                        changed.draft.blocks.find(
                          (x: Row) => x.id === b.id,
                        ).disposition = e.target.value;
                        D(changed);
                        R(pretty(changed.draft));
                      }}
                    >
                      {[
                        "unreviewed",
                        "approved",
                        "illustrative",
                        "reference",
                        "excluded",
                      ].map((v) => (
                        <option key={v}>{v}</option>
                      ))}
                    </select>
                  </div>
                ))}
                <div className="actions">
                  <button
                    className="outline"
                    onClick={() =>
                      run(async () => {
                        await json(
                          root + "/models/" + mid + "/draft",
                          "PATCH",
                          draft.draft,
                          { "If-Match": String(draft.rev) },
                        );
                        return "Dispositions saved.";
                      }, true)
                    }
                  >
                    Save dispositions
                  </button>
                </div>
                {activeBlock && (
                  <div className="reviewpair">
                    <section>
                      <label>
                        Source passage
                        <select
                          value={activeBlock.id}
                          onChange={(e) => FB(e.target.value)}
                        >
                          {blocks.map((b) => (
                            <option key={b.id} value={b.id}>
                              {b.id}
                            </option>
                          ))}
                        </select>
                      </label>
                      <p>{activeBlock.text}</p>
                      <small>{pretty(activeBlock.locator)}</small>
                    </section>
                    <section>
                      <b>Rules using this passage</b>
                      {sourceRules.length ? (
                        sourceRules.map((rule) => (
                          <details key={rule.rule_id}>
                            <summary>{rule.rule_id}</summary>
                            <pre>{pretty(rule)}</pre>
                          </details>
                        ))
                      ) : (
                        <p className="muted">
                          Reference passage or unmapped clause.
                        </p>
                      )}
                    </section>
                  </div>
                )}
                <label>
                  Review reason
                  <input value={why} onChange={(e) => W(e.target.value)} />
                </label>
                <div className="actions">
                  <button
                    className="outline"
                    onClick={() =>
                      run(async () => {
                        await json(
                          root + "/models/" + mid + "/reviews",
                          "POST",
                          {
                            revision: draft.rev,
                            approve: false,
                            reason: why,
                          },
                        );
                        return "Revision rejected.";
                      }, true)
                    }
                  >
                    Reject
                  </button>
                  <button
                    className="primary"
                    onClick={() =>
                      run(async () => {
                        await json(
                          root + "/models/" + mid + "/reviews",
                          "POST",
                          {
                            revision: draft.rev,
                            approve: true,
                            reason: why,
                          },
                        );
                        return "Revision approved. Next: build it in Model Builder → Build & test.";
                      }, true)
                    }
                  >
                    Approve revision
                  </button>
                  <button className="outline" onClick={() => toBuilder(4)}>
                    Next: Build model
                    <ArrowRight size={15} />
                  </button>
                </div>
              </div>
            )}
          </>
        )}

        {/* EVALUATIONS */}
        {page === "Evaluations" && mid && (
          <>
            <div className="panel pad">
              <h2>
                Case suite{" "}
                <Tip text="Each case gives a goal, input facts and the expected output. The build qualifies when every case passes." />
              </h2>
              {buildSelect}
              <label>
                Expected outcomes
                <textarea
                  className="code tall"
                  value={casejson}
                  onChange={(e) => C(e.target.value)}
                />
              </label>
              <div className="actions">
                <button
                  className="primary"
                  disabled={
                    busy || loadingDraft || !bid || casejson.trim() === "[]"
                  }
                  onClick={() =>
                    run(async () => {
                      const cs = await json(root + "/evaluation-sets", "POST", {
                        model: mid,
                        cases: JSON.parse(casejson),
                      });
                      const j = await json(root + "/evaluations", "POST", {
                        build: bid,
                        set: cs.id,
                      });
                      await waitJob(j.id);
                      return (await json(root + "/evaluations/" + j.id)).result;
                    })
                  }
                >
                  <Play size={14} />
                  Run evaluation
                </button>
                <button
                  className="outline"
                  disabled={!bid}
                  title="Compare the current draft with the selected build"
                  onClick={() =>
                    run(() =>
                      json(
                        root + "/models/" + mid + "/compare?baseline=" + bid,
                      ),
                    )
                  }
                >
                  Find changed cases
                </button>
              </div>
            </div>
            <div className="panel pad">
              <h2>
                Test a single case{" "}
                <Tip text="Evaluate one goal with your own facts against a deployment. Inspect only reads; simulate and live may call connectors." />
              </h2>
              <div className="formgrid">
                <label>
                  Deployment
                  <select value={envmodel} onChange={(e) => AM(e.target.value)}>
                    {deploys.map((d) => (
                      <option key={d.id}>{d.id}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Goal
                  <select value={goal} onChange={(e) => G(e.target.value)}>
                    {Object.keys(draft?.draft.goals || {}).map((g) => (
                      <option key={g}>{g}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Execution mode
                  <select value={mode} onChange={(e) => M(e.target.value)}>
                    {["inspect", "simulate", "live"].map((s) => (
                      <option key={s}>{s}</option>
                    ))}
                  </select>
                </label>
              </div>
              <label>
                Facts (JSON)
                <textarea
                  className="code"
                  value={facts}
                  onChange={(e) => FA(e.target.value)}
                />
              </label>
              <button
                className="primary"
                disabled={busy || !envmodel || !goal}
                onClick={() =>
                  run(() =>
                    evaluateModel({
                      model: envmodel,
                      goal,
                      mode: mode as EvaluationInput["mode"],
                      facts: JSON.parse(facts),
                    }),
                  )
                }
              >
                <Play size={14} />
                Evaluate
              </button>
            </div>
          </>
        )}

        {/* DEPLOYMENTS */}
        {page === "Deployments" && mid && (
          <>
            <div className="panel pad">
              <h2>Deploy a build</h2>
              <div className="formgrid">
                {buildSelect}
                <label>
                  Environment
                  <select value={env} onChange={(e) => ENV(e.target.value)}>
                    {["development", "staging", "production"].map((e) => (
                      <option key={e}>{e}</option>
                    ))}
                  </select>
                </label>
              </div>
              <div className="actions">
                <button
                  className="primary"
                  disabled={!bid || busy}
                  onClick={() =>
                    run(
                      () =>
                        json(root + "/deployments", "POST", {
                          build: bid,
                          environment: env,
                          expected_generation:
                            deploys.find((d) => d.environment === env)?.rev ||
                            0,
                        }),
                      true,
                    )
                  }
                >
                  <GitBranch size={15} />
                  Deploy build
                </button>
              </div>
            </div>
            <h2>
              Active releases{" "}
              <Tip text="Each deploy to an environment increases its generation. Roll back restores the previous build." />
            </h2>
            {deploys.map((a) => (
              <div className="panel pad" key={a.id}>
                <div className="row">
                  <b>{a.id}</b>
                  <i>Generation {a.rev}</i>
                </div>
                <p className="mono">{a.digest}</p>
                <button
                  className="outline"
                  disabled={!a.previous || busy}
                  onClick={() =>
                    run(
                      () =>
                        json(
                          root + "/deployments/" + a.id + "/rollback",
                          "POST",
                          { expected_generation: a.rev },
                        ),
                      true,
                    )
                  }
                >
                  Roll back
                </button>
              </div>
            ))}
            {!deploys.length && (
              <p className="muted">No releases yet for this model.</p>
            )}
          </>
        )}

        {/* OPERATIONS */}
        {page === "Operations" && (
          <>
            {tabs([
              "Health",
              "Access & keys",
              "Connectors",
              "Use outside LogicFoundry",
            ])}
            {tab === "Use outside LogicFoundry" && (
              <LibraryGuide space={space} mid={mid} />
            )}
            {tab === "Health" && (
              <>
                <div className="stats">
                  {[
                    ["Models", space.models.length],
                    ["Deployments", space.deployments.length],
                    ["Recent jobs", space.jobs.length],
                  ].map(([s, n]) => (
                    <div key={s}>
                      <small>{s}</small>
                      <strong>{n}</strong>
                    </div>
                  ))}
                </div>
                <h2>
                  Small language model engine{" "}
                  <Tip text="The optional SLM (llama.cpp on CPU) phrases answers from LKM evidence. Without it, the LKM composer answers on its own." />
                </h2>
                <div className="panel pad">
                  <div className="row between">
                    <div>
                      <b>
                        {thinkStatus?.configured_model || "Qwen3.5-0.8B"} (
                        {thinkStatus?.quant || "Q4_K_M"})
                      </b>
                      <p className="muted" style={{ margin: "4px 0 0" }}>
                        {thinkStatus?.live
                          ? `Live at ${thinkStatus.url} · ${thinkStatus.threads} CPU threads · ${thinkStatus.gguf_size_mb} MB GGUF`
                          : thinkStatus?.gguf_installed
                            ? `Model ready (${thinkStatus.gguf_size_mb} MB), server stopped`
                            : "Not installed. Run `make thinking-setup` to download llama.cpp and the GGUF model."}
                      </p>
                    </div>
                    <div className="actions">
                      {!thinkStatus?.live && thinkStatus?.gguf_installed && (
                        <button
                          className="primary"
                          disabled={busy}
                          onClick={() =>
                            run(async () => {
                              const st = await json(
                                root + "/thinking/start",
                                "POST",
                              );
                              TS(st);
                              return st;
                            })
                          }
                        >
                          Start engine
                        </button>
                      )}
                      <button
                        className="outline"
                        disabled={busy || !thinkStatus?.live}
                        onClick={() =>
                          run(() => json(root + "/thinking/test", "POST"))
                        }
                      >
                        Benchmark CPU speed
                      </button>
                    </div>
                  </div>
                </div>
                <h2>Worker activity</h2>
                <div className="panel">
                  {space.jobs.map((j) => (
                    <button
                      className="listrow"
                      key={j.id}
                      title="Show job details"
                      onClick={() => run(() => json(root + "/jobs/" + j.id))}
                    >
                      <Clock3 size={16} />
                      <span>
                        <b>{j.type}</b>
                        <small>{j.id}</small>
                      </span>
                      <i>{j.status}</i>
                    </button>
                  ))}
                  {!space.jobs.length && (
                    <p className="pad muted">No worker jobs yet.</p>
                  )}
                </div>
              </>
            )}
            {tab === "Access & keys" && (
              <>
                <div className="panel pad">
                  <h2>
                    Project access{" "}
                    <Tip text="Grant a person (by their sign-in subject) a role on the current project." />
                  </h2>
                  <div className="formgrid">
                    <label>
                      OIDC subject
                      <input
                        value={member}
                        placeholder="e.g. jane@example.com"
                        onChange={(e) => MB(e.target.value)}
                      />
                    </label>
                    <label>
                      Role
                      <select
                        value={memberRole}
                        onChange={(e) => MR(e.target.value)}
                      >
                        {ROLES.map((v) => (
                          <option key={v}>{v}</option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <button
                    className="outline"
                    disabled={!member}
                    onClick={() =>
                      run(() =>
                        json(root + "/members", "POST", {
                          subject: member,
                          role: memberRole,
                          projects: [project],
                        }),
                      )
                    }
                  >
                    Grant project access
                  </button>
                </div>
                <div className="panel pad">
                  <h2>
                    Developer API keys{" "}
                    <Tip text="Keys are scoped to the current project. Use them as the api_key of any OpenAI-compatible SDK." />
                  </h2>
                  <label>
                    Service account name
                    <input
                      value={keyname}
                      placeholder="e.g. claims-portal"
                      onChange={(e) => K(e.target.value)}
                    />
                  </label>
                  <div className="actions">
                    <button
                      className="primary"
                      disabled={!keyname}
                      onClick={() =>
                        run(() =>
                          json(root + "/keys", "POST", {
                            name: keyname,
                            projects: [project],
                          }),
                        )
                      }
                    >
                      Create scoped key
                    </button>
                    <button
                      className="outline"
                      onClick={() =>
                        run(async () => {
                          AD(await json(root + "/keys"));
                        })
                      }
                    >
                      Show keys
                    </button>
                    <button
                      className="outline"
                      onClick={() => run(() => json(root + "/audit"))}
                    >
                      View audit log
                    </button>
                  </div>
                  {adminData.map((k) => (
                    <div className="row clause" key={k.id}>
                      <b>{k.actor}</b>
                      <small>{k.active ? "Active" : "Revoked"}</small>
                      <button
                        className="outline"
                        disabled={!k.active}
                        onClick={() =>
                          run(async () => {
                            await json(root + "/keys/" + k.id, "DELETE");
                            AD(await json(root + "/keys"));
                          })
                        }
                      >
                        Revoke
                      </button>
                    </div>
                  ))}
                </div>
              </>
            )}
            {tab === "Connectors" && (
              <div className="panel pad">
                <h2>
                  Register a connector{" "}
                  <Tip text="A versioned HTTP capability that rules can call, such as a live outage or account lookup." />
                </h2>
                <p className="muted">Requires an administrator identity.</p>
                <textarea
                  className="code"
                  aria-label="Connector definition"
                  value={toolRaw}
                  onChange={(e) => TR(e.target.value)}
                />
                <button
                  className="primary"
                  onClick={() =>
                    run(() =>
                      json(root + "/tools", "POST", JSON.parse(toolRaw)),
                    )
                  }
                >
                  Register connector
                </button>
              </div>
            )}
          </>
        )}
      </section>
    </main>
  );
}
