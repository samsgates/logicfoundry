"use client";
import { useEffect, useRef, useState } from "react";
import {
  Upload,
  FileText,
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
import { Tip } from "./guide";
import { DatasetImport, DatasetStructure } from "./knowledge";
import LibraryGuide from "./library";
import { RulesReview, Evaluations } from "./review";
import ManageProjects from "./manage";

const DATASET_RE = /\.(jsonl|ndjson|json|csv|tsv)$/i;

type Props = {
  page: string;
  space: Space;
  user: Row;
  project: string;
  mid: string;
  go: (page: string) => void;
  toBuilder: (step: number) => void;
  onDeleted: (kind: "model" | "project", id: string) => Promise<void>;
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
  "Rules & review":
    "Check what the model will decide, classify its source passages, and approve the revision.",
  Evaluations:
    "Test a build against cases with known answers before you deploy it.",
  Deployments: "Release a build to an environment, or roll back.",
  Operations:
    "Engine health, background jobs, access, API keys, connectors, and running models outside LogicFoundry.",
};
export default function Workbench({
  page,
  space,
  user,
  project,
  mid,
  go,
  toBuilder,
  onDeleted,
  refresh,
}: Props) {
  const [sources, SS] = useState<Row[]>([]),
    [draft, D] = useState<Row | null>(null),
    [out, O] = useState<unknown>(null),
    [err, E] = useState(""),
    [busy, B] = useState(false),
    [selected, F] = useState(""),
    [bid, BI] = useState(""),
    [env, ENV] = useState("staging"),
    [tab, T] = useState(
      (page === "Operations" &&
        typeof window !== "undefined" &&
        sessionStorage.getItem("lf-ops-tab")) ||
        "Health",
    ),
    [toolRaw, TR] = useState(
      '{"name":"get_portal_outage","project":"lab","effect":"read"}',
    ),
    [keyname, K] = useState("");
  const [member, MB] = useState(""),
    [memberRole, MR] = useState("author"),
    [adminData, AD] = useState<Row[]>([]),
    [okfEdit, OE] = useState(""),
    [okfStatus, OS] = useState<Row | null>(null),
    [datasets, DS] = useState(false),
    [thinkStatus, TS] = useState<Row | null>(null);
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
            sessionStorage.setItem("lf-ops-tab", s);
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
        {page === "Rules & review" && mid && draft && (
          <RulesReview {...{ mid, user, draft, busy, run, toBuilder }} />
        )}

        {/* EVALUATIONS */}
        {page === "Evaluations" && mid && draft && (
          <Evaluations {...{ mid, space, user, draft, busy, run }} />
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
              "Projects & models",
              "Connectors",
              "Use outside LogicFoundry",
            ])}
            {tab === "Projects & models" && (
              <ManageProjects {...{ space, user, busy, run, onDeleted }} />
            )}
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
