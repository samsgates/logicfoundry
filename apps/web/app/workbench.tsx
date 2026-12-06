"use client";
import { useEffect, useRef, useState } from "react";
import {
  Upload,
  FileText,
  Plus,
  Play,
  GitBranch,
  Box,
  CheckCircle2,
  ArrowDownToLine,
  RefreshCw,
  Layers,
  Database,
  Clock3,
} from "lucide-react";
import { api, json, root, waitJob, Row, Space } from "./client";
import { evaluateModel, EvaluationInput } from "./sdk";
type Props = {
  page: string;
  space: Space;
  user: Row;
  project: string;
  mid: string;
  setMid: (id: string) => void;
  setProject: (id: string) => void;
  refresh: () => Promise<Space>;
};
const pretty = (x: unknown) => JSON.stringify(x, null, 2);
export default function Workbench({
  page,
  space,
  user,
  project,
  mid,
  setMid,
  setProject,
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
    [title, N] = useState(""),
    [tab, T] = useState("Editor"),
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
    [thinkStatus, TS] = useState<Row | null>(null);
  const blocks: Row[] = draft?.draft.blocks || [],
    activeBlock = blocks.find((v) => v.id === focusBlock) || blocks[0];
  const sourceRules: Row[] = (draft?.draft.rules || []).filter((v: Row) =>
    v.evidence_ids.includes(activeBlock?.id),
  );
  const models = space.models.filter((v) => v.project === project),
    builds = space.builds.filter((b) => b.model === mid),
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
      BI((selected) => available.some((build) => build.id === selected) ? selected : available[0]?.id || "");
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
    if (page === "Operations") {
      json(root + "/thinking/status")
        .then((v) => TS(v))
        .catch(() => TS(null));
    }
    BI(builds[0]?.id || "");
    AM(deploys[0]?.id || "");
    return () => { loadGeneration.current += 1; };
  }, [mid, page]);
  async function run(fn: () => Promise<any>, update = false) {
    E("");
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
  const slug = (s: string) =>
    s
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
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
  const fileSelect = (
    <label>
      Model
      <select value={mid} onChange={(e) => setMid(e.target.value)}>
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name}
          </option>
        ))}
      </select>
    </label>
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
  return (
    <main className="workscroll">
      <section className="work">
        <div className="worktitle">
          <div>
            <h1>{page}</h1>
            <p>
              {
                (
                  {
                    Knowledge:
                      "Inspect source documents, extracted clauses and evidence.",
                    "Model studio":
                      "Author the rules and language your model understands.",
                    Evaluations:
                      "Run a case suite against an immutable model build.",
                    Deployments:
                      "Promote a qualified build or restore a previous release.",
                    Operations:
                      "Monitor worker jobs and manage workspace access.",
                  } as Row
                )[page]
              }
            </p>
          </div>
          <button
            className="icon bordered"
            disabled={busy}
            title="Refresh"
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
        {page !== "Operations" && (
          <div className="filterbar">
            {fileSelect}
            {page === "Deployments" && buildSelect}
          </div>
        )}
        {page === "Knowledge" && (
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
              <small>PDF · DOC · DOCX · Markdown · TXT</small>
              <input
                type="file"
                disabled={busy || !mid}
                multiple
                accept=".pdf,.doc,.docx,.md,.txt"
                onChange={(e) => upload(e.target.files)}
              />
            </label>
            <h2>
              Source library <em>{sources.length}</em>
            </h2>
            <div className="panel">
              {sources.map((s) => (
                <button className="listrow" key={s.id} onClick={() => F(s.id)}>
                  <FileText size={18} />
                  <span>
                    <b>{s.name}</b>
                    <small>
                      {s.blocks?.length || 0} evidence blocks ·{" "}
                      {Math.ceil((s.size || 0) / 1024)} KB
                      {s.okf_provider ? ` · OKF (${s.okf_provider})` : ""}
                    </small>
                  </span>
                  <i>{s.status}</i>
                </button>
              ))}
              {!sources.length && (
                <p className="pad muted">Upload a document to begin.</p>
              )}
            </div>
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
                    onClick={() =>
                      run(async () => {
                        const u = await json(
                          root + "/sources/" + chosen.id + "/convert-okf",
                          "POST",
                        );
                        if (u.job) await waitJob(u.job);
                        return "Converted source to OKF via DeepSeek.";
                      }, true)
                    }
                  >
                    <RefreshCw size={14} />
                    {chosen.okf_markdown ? "Re-convert OKF" : "Convert to OKF (DeepSeek)"}
                  </button>
                  <button
                    className="primary"
                    disabled={busy || chosen.status !== "ready"}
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
                </div>
                {chosen.error && <p>{chosen.error}</p>}
                {chosen.okf_error && (
                  <p className="muted">OKF note: {chosen.okf_error}</p>
                )}
                {chosen.okf_markdown !== undefined && (
                  <details style={{ margin: "12px 0" }}>
                    <summary>
                      OKF document (editable)
                      {chosen.okf_meta?.type ? ` · ${chosen.okf_meta.type}` : ""}
                      {chosen.verification
                        ? ` · ${Math.round((chosen.verification.grounded_ratio || 0) * 100)}% anchored`
                        : ""}
                      {chosen.okf_meta?.tags?.length
                        ? ` · ${chosen.okf_meta.tags.join(", ")}`
                        : ""}
                    </summary>
                    <textarea
                      className="code tall"
                      style={{ marginTop: 8 }}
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
                        Save OKF changes
                      </button>
                    </div>
                  </details>
                )}
                {chosen.blocks?.map((b: Row) => (
                  <div className="clause" key={b.id}>
                    <small>
                      {b.id}
                      {b.concept_type ? ` · ${b.concept_type}` : ""}
                      {b.tags?.length ? ` · [${b.tags.join(", ")}]` : ""} ·{" "}
                      {pretty(b.locator)}
                    </small>
                    {b.title && (
                      <p style={{ fontWeight: 600, marginBottom: 4 }}>{b.title}</p>
                    )}
                    <p>{b.text}</p>
                    {chosen.name.toLowerCase().endsWith(".pdf") && (
                      <details>
                        <summary>Original page region</summary>
                        <img
                          loading="lazy"
                          style={{
                            maxWidth: "100%",
                            borderRadius: 6,
                            marginTop: 8,
                          }}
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
              </div>
            )}
          </>
        )}
        {page === "Model studio" && (
          <>
            <div className="tabs">
              {[
                "Editor",
                "Review",
                "Projects",
                "Tools",
                "Inspect",
                "Integrate",
              ].map((s) => (
                <button
                  className={tab === s ? "sel" : ""}
                  key={s}
                  onClick={() => T(s)}
                >
                  {s}
                </button>
              ))}
            </div>
            {tab === "Editor" && draft && (
              <>
                <div className="stats">
                  {[
                    ["Goals", Object.keys(draft.draft.goals).length],
                    ["Rules", draft.draft.rules.length],
                    ["Evidence blocks", draft.draft.blocks.length],
                  ].map(([label, n]) => (
                    <div key={label}>
                      <small>{label}</small>
                      <strong>{n}</strong>
                    </div>
                  ))}
                </div>
                <div className="panel pad">
                  <div className="row">
                    <h2>Model definition</h2>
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
                <h2>Review revision {draft.rev}</h2>
                <p className="muted">
                  Inspect each clause, then approve the revision using a
                  separate reviewer identity.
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
                      run(
                        () =>
                          json(root + "/models/" + mid + "/reviews", "POST", {
                            revision: draft.rev,
                            approve: false,
                            reason: why,
                          }),
                        true,
                      )
                    }
                  >
                    Reject
                  </button>
                  <button
                    className="primary"
                    onClick={() =>
                      run(
                        () =>
                          json(root + "/models/" + mid + "/reviews", "POST", {
                            revision: draft.rev,
                            approve: true,
                            reason: why,
                          }),
                        true,
                      )
                    }
                  >
                    Approve revision
                  </button>
                  <button
                    className="outline"
                    onClick={() =>
                      run(async () => {
                        const j = await json(root + "/builds", "POST", {
                          model: mid,
                        });
                        await waitJob(j.id);
                        return "Build completed: " + j.id;
                      }, true)
                    }
                  >
                    Compile build
                  </button>
                </div>
              </div>
            )}
            {tab === "Projects" && (
              <div className="panel pad">
                <h2>Create a project or model</h2>
                <label>
                  Name
                  <input
                    placeholder="Customer operations"
                    value={title}
                    onChange={(e) => N(e.target.value)}
                  />
                </label>
                <div className="actions">
                  <button
                    className="outline"
                    disabled={!title}
                    onClick={() =>
                      run(async () => {
                        const p = await json(root + "/projects", "POST", {
                          name: title,
                          slug: slug(title),
                        });
                        await refresh();
                        setProject(p.id);
                        return p.id;
                      })
                    }
                  >
                    Create project
                  </button>
                  <button
                    className="primary"
                    disabled={!title || !project}
                    onClick={() =>
                      run(async () => {
                        const m = await json(root + "/models", "POST", {
                          name: title,
                          slug: slug(title),
                          project,
                        });
                        await refresh();
                        setMid(m.id);
                        return m.id;
                      })
                    }
                  >
                    Create model
                  </button>
                </div>
              </div>
            )}
            {tab === "Tools" && (
              <div className="panel pad">
                <h2>Connector registration</h2>
                <p className="muted">
                  Register a versioned HTTP capability using an administrator
                  identity.
                </p>
                <textarea
                  className="code"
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
            {tab === "Integrate" && (
              <div className="panel pad">
                <h2>Application integration</h2>
                <label>
                  API base URL
                  <input readOnly value={location.origin + "/v1"} />
                </label>
                <p>
                  Issue a scoped developer key in Operations, then use the
                  deployed model identifier in your SDK.
                </p>
                <pre>
                  {[
                    "from openai import OpenAI",
                    "import os",
                    'client = OpenAI(base_url="' +
                      location.origin +
                      '/v1", api_key=os.environ["LF_API_KEY"])',
                    "reply = client.chat.completions.create(",
                    '    model="' + (deploys[0]?.id || mid + ":staging") + '",',
                    '    messages=[{"role":"user","content":"What is the standard notice window?"}]',
                    ")",
                    "print(reply.choices[0].message.content)",
                  ].join("\n")}
                </pre>
                <button
                  className="outline"
                  disabled={!deploys.length}
                  onClick={() =>
                    run(() =>
                      json(root + "/models/" + deploys[0].id + "/capabilities"),
                    )
                  }
                >
                  Inspect capabilities
                </button>
              </div>
            )}
            {tab === "Inspect" && (
              <div className="panel pad">
                <h2>Evaluate a typed goal</h2>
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
                  Facts
                  <textarea
                    className="code"
                    value={facts}
                    onChange={(e) => FA(e.target.value)}
                  />
                </label>
                <label>
                  Execution mode
                  <select value={mode} onChange={(e) => M(e.target.value)}>
                    {["inspect", "simulate", "live"].map((s) => (
                      <option key={s}>{s}</option>
                    ))}
                  </select>
                </label>
                <button
                  className="primary"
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
            )}
          </>
        )}
        {page === "Evaluations" && (
          <div className="panel pad">
            <h2>Case suite</h2>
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
                disabled={busy || loadingDraft || !bid || casejson.trim() === "[]"}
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
                onClick={() =>
                  run(() =>
                    json(root + "/models/" + mid + "/compare?baseline=" + bid),
                  )
                }
              >
                Find changed cases
              </button>
            </div>
          </div>
        )}
        {page === "Deployments" && (
          <>
            <div className="panel pad">
              <h2>Promote a model</h2>
              <label>
                Environment
                <select value={env} onChange={(e) => ENV(e.target.value)}>
                  {["development", "staging", "production"].map((e) => (
                    <option key={e}>{e}</option>
                  ))}
                </select>
              </label>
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
                {bid && (
                  <a
                    className="outline"
                    href={root + "/builds/" + bid + "/export"}
                  >
                    Export .lkm
                  </a>
                )}
              </div>
            </div>
            <h2>Active releases</h2>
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
          </>
        )}
        {page === "Operations" && (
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
            <h2>Thinking Engine (llama.cpp)</h2>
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
                        ? `Model ready (${thinkStatus.gguf_size_mb} MB) — server stopped`
                        : "Run `make thinking-setup` to download llama.cpp and GGUF model."}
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
                      Start llama-server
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
            <div className="panel pad">
              <h2>Membership</h2>
              <label>
                OIDC subject
                <input value={member} onChange={(e) => MB(e.target.value)} />
              </label>
              <label>
                Role
                <select value={memberRole} onChange={(e) => MR(e.target.value)}>
                  {[
                    "author",
                    "reviewer",
                    "operator",
                    "developer",
                    "auditor",
                    "admin",
                  ].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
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
              <h2>Developer API key</h2>
              <label>
                Service account name
                <input value={keyname} onChange={(e) => K(e.target.value)} />
              </label>
              <div className="actions">
                <button
                  className="outline"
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
                  onClick={() => run(() => json(root + "/audit"))}
                >
                  View audit log
                </button>
                <button
                  className="outline"
                  onClick={() =>
                    run(async () => {
                      AD(await json(root + "/keys"));
                    })
                  }
                >
                  Manage keys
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
      </section>
    </main>
  );
}
