"use client";
import { useEffect, useState } from "react";
import {
  Sparkles,
  Upload,
  Cpu,
  Hammer,
  Download,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  Copy,
  Check,
  MessageSquare,
  BookOpen,
  ShieldCheck,
} from "lucide-react";
import { json, root, waitJob, Row, Space } from "./client";
import { Tip } from "./guide";

type Props = {
  space: Space;
  user: Row;
  project: string;
  mid: string;
  step: number;
  setStep: (n: number) => void;
  setMid: (id: string) => void;
  setProject: (id: string) => void;
  setAlias: (id: string) => void;
  openPlayground: (aliasId: string) => void;
  go: (page: string) => void;
  refresh: () => Promise<Space>;
};

const STEPS = [
  { id: 1, label: "Create", icon: Sparkles },
  { id: 2, label: "Knowledge", icon: Upload },
  { id: 3, label: "Compile", icon: Cpu },
  { id: 4, label: "Build & test", icon: Hammer },
  { id: 5, label: "Export", icon: Download },
] as const;

export default function Builder({
  space,
  project,
  mid,
  step,
  setStep,
  setMid,
  setProject,
  setAlias,
  openPlayground,
  go,
  refresh,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [busyMsg, setBusyMsg] = useState("");
  const [err, setErr] = useState("");
  const [notice, setNotice] = useState("");

  // Step 1 form
  const [modelName, setModelName] = useState("");
  const [projectName, setProjectName] = useState("");
  const [description, setDescription] = useState("");
  const [workflowMode, setWorkflowMode] = useState<"simple" | "governed">(
    "simple",
  );
  const [sampleQs, setSampleQs] = useState("");
  const [domain, setDomain] = useState("general");
  // Industry profiles; empty when the API does not offer them.
  const [domains, setDomains] = useState<Row[]>([]);

  // Step 2 summary (sources are managed on the Knowledge screen)
  const [sources, setSources] = useState<Row[]>([]);
  const [okfStatus, setOkfStatus] = useState<Row | null>(null);

  // Step 3 compile
  const [useTeacher, setUseTeacher] = useState(true);
  const [compileReport, setCompileReport] = useState<Row | null>(null);

  // Step 4 build & scorecard
  const [scorecard, setScorecard] = useState<Row | null>(null);

  // Step 5 export
  const [exportBuild, setExportBuild] = useState("");
  const [snippetTab, setSnippetTab] = useState<"cli" | "python" | "curl">(
    "python",
  );
  const [copied, setCopied] = useState(false);
  const [prompts, setPrompts] = useState<string[]>([]);

  const activeModel = space.models.find((m) => m.id === mid);
  const domainOf = (id?: string) =>
    domains.find((d) => d.id === (id || "general"));
  const activeDomain = domainOf(activeModel?.domain);
  const governed = (activeModel?.workflow_mode || "simple") === "governed";
  const modelBuilds = space.builds.filter((b) => b.model === mid);
  const latestBuild = modelBuilds[0];
  const chosenBuild =
    modelBuilds.find((b) => b.id === exportBuild) || latestBuild;
  const modelDeploys = space.deployments.filter((d) => d.model === mid);
  const previewAlias =
    modelDeploys.find((d) => d.environment === "preview")?.id ||
    modelDeploys[0]?.id ||
    "";
  const readySources = sources.filter((s) => s.status === "ready");
  const warnings = sources.reduce(
    (n, s) => n + (s.verification?.fidelity_warnings?.length || 0),
    0,
  );

  async function loadModelState(targetMid = mid) {
    json(root + "/okf/status")
      .then(setOkfStatus)
      .catch(() => setOkfStatus(null));
    if (!targetMid) {
      setSources([]);
      return;
    }
    try {
      setSources(await json(root + "/models/" + targetMid + "/sources"));
    } catch {
      setSources([]);
    }
  }

  useEffect(() => {
    loadModelState(mid);
    const m = space.models.find((x) => x.id === mid);
    setCompileReport(m?.compile_report || null);
    const b = space.builds.find((x) => x.model === mid);
    setScorecard(b?.scorecard || null);
    setExportBuild("");
  }, [mid]);

  useEffect(() => {
    json(root + "/domains")
      .then((d) => setDomains(Array.isArray(d) ? d : []))
      .catch(() => setDomains([]));
  }, []);

  async function changeDomain(id: string) {
    await runAction("Updating the industry profile…", async () => {
      await json(root + "/models/" + mid + "/settings", "PATCH", {
        domain: id,
      });
      await refresh();
      setNotice(
        `Industry set to ${domainOf(id)?.label || id}. Rebuild the model to apply it.`,
      );
    });
  }

  const domainHelp = (id: string) => {
    const d = domainOf(id);
    return d ? (
      <small className="fieldhelp">
        {d.description}
        {d.disclaimer ? ` Answers end with: “${d.disclaimer}”` : ""}
      </small>
    ) : null;
  };

  useEffect(() => {
    if (previewAlias && step === 5)
      json(root + "/models/" + previewAlias + "/capabilities")
        .then((c) => setPrompts(c.prompts || []))
        .catch(() => setPrompts([]));
  }, [previewAlias, step]);

  async function runAction(label: string, fn: () => Promise<void>) {
    setErr("");
    setNotice("");
    setBusy(true);
    setBusyMsg(label);
    try {
      await fn();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
      setBusyMsg("");
    }
  }

  async function handleCreateModel() {
    if (!modelName.trim()) {
      setErr("Enter a model name to continue.");
      return;
    }
    await runAction("Creating the model…", async () => {
      const qs = sampleQs
        .split("\n")
        .map((x) => x.trim())
        .filter(Boolean);
      const res = await json(root + "/quick-models", "POST", {
        name: modelName.trim(),
        project: projectName.trim() ? undefined : project || undefined,
        project_name: projectName.trim() || undefined,
        description: description.trim(),
        workflow_mode: workflowMode,
        sample_questions: qs,
        ...(domains.length ? { domain } : {}),
      });
      await refresh();
      setProject(res.project.id);
      setMid(res.model.id);
      setModelName("");
      setProjectName("");
      setDescription("");
      setSampleQs("");
      setNotice(
        `Created “${res.model.name}”. Next, add the documents it should learn from.`,
      );
      setStep(2);
    });
  }

  async function handleCompile() {
    if (!mid) return;
    await runAction(
      useTeacher && okfStatus?.deepseek_configured
        ? "Compiling knowledge and running teacher enrichment…"
        : "Compiling knowledge into concepts, rules and questions…",
      async () => {
        const res = await json(root + "/models/" + mid + "/compile", "POST", {
          use_deepseek_teacher:
            useTeacher && Boolean(okfStatus?.deepseek_configured),
        });
        setCompileReport(res.report);
        await refresh();
        setNotice(
          `Compiled ${res.report.concepts} concepts, ${res.report.rules} rules and ${res.report.questions} synthetic questions.`,
        );
      },
    );
  }

  async function handleBuild() {
    if (!mid) return;
    await runAction(
      "Training the CPU model, indexing evidence and packaging the .lkm file…",
      async () => {
        const res = await json(
          root + "/models/" + mid + "/quick-build",
          "POST",
          { auto_preview: true },
        );
        const done = await waitJob(res.id);
        if (done.scorecard) setScorecard(done.scorecard);
        await refresh();
        if (res.preview_alias) setAlias(res.preview_alias);
        setNotice(
          `Build complete. Quality score ${done.scorecard?.overall_score ?? "—"}/100. Preview is live at ${res.preview_alias}.`,
        );
      },
    );
  }

  function copySnippet(text: string) {
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    });
  }

  const origin =
    typeof window !== "undefined"
      ? window.location.origin
      : "http://localhost:3000";
  const modelSlug = mid || "my-model";
  const activeAlias = previewAlias || `${modelSlug}:preview`;
  const ask = prompts[0] || "Ask a domain question";

  const snippets = {
    python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${origin}/v1", api_key="<YOUR_LF_API_KEY>")\n\n# Natural text answer (grounded + cited)\nreply = client.chat.completions.create(\n    model="${activeAlias}",\n    messages=[{"role": "user", "content": "${ask}"}],\n)\nprint(reply.choices[0].message.content)\n\n# Structured JSON output (like LLM response_format)\njson_reply = client.chat.completions.create(\n    model="${activeAlias}",\n    messages=[{"role": "user", "content": "${ask}"}],\n    response_format={"type": "json_object"},\n)\nprint(json_reply.choices[0].message.content)`,
    curl: `curl -sS ${origin}/v1/chat/completions \\\n  -H "Authorization: Bearer \${LF_API_KEY}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${activeAlias}","messages":[{"role":"user","content":"${ask}"}],"response_format":{"type":"json_object"}}'`,
    cli: `# Run the exported .lkm on any server with the lkm Python library\npip install "logicfoundry-lkm[serve] @ git+https://github.com/samsgates/logicfoundry"\nexport LKM_PUBLIC_KEY=<copy from Operations → Use outside LogicFoundry>\n\n# Serve it as an OpenAI-compatible API, paired with Qwen3 on CPU (or --llm none / ollama / openai)\nlkm serve ${modelSlug}.lkm --port 8095 --llm managed\n\n# Query it with any OpenAI-compatible client:\ncurl -sS http://127.0.0.1:8095/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${modelSlug}","messages":[{"role":"user","content":"${ask}"}]}'`,
  };

  const stepDone = {
    1: Boolean(mid),
    2: readySources.length > 0,
    3: Boolean(compileReport || activeModel?.compile_report),
    4: Boolean(latestBuild),
    5: Boolean(latestBuild),
  } as Record<number, boolean>;

  const next = (n: number, label: string, enabled = true) => (
    <button
      className="outline"
      disabled={busy || !enabled}
      onClick={() => setStep(n)}
    >
      {label}
      <ArrowRight size={15} />
    </button>
  );

  return (
    <main className="workscroll">
      <section className="work">
        <div className="worktitle">
          <div>
            <h1>Model Builder</h1>
            <p>
              Turn your documents into a Logical Knowledge Model in five steps.
              No fine-tuning, no GPU.
            </p>
          </div>
          {activeModel && (
            <div className="pillrow">
              <span className="pill">
                Model: <b>{activeModel.name}</b>
              </span>
              {activeDomain && (
                <span className="pill" title={activeDomain.description}>
                  {activeDomain.label}
                </span>
              )}
              <span
                className="pill"
                title={
                  governed
                    ? "Builds need an approved revision in Rules & review"
                    : "Compile, build and preview in one click"
                }
              >
                {governed ? "Governed mode" : "Simple mode"}
              </span>
            </div>
          )}
        </div>

        <div className="stepper" role="tablist" aria-label="Build steps">
          {STEPS.map(({ id, label, icon: Icon }) => {
            const active = step === id;
            const done = stepDone[id];
            return (
              <button
                key={id}
                role="tab"
                aria-selected={active}
                className={
                  "stepbtn " + (active ? "active " : "") + (done ? "done" : "")
                }
                onClick={() => {
                  setStep(id);
                  setErr("");
                  setNotice("");
                }}
              >
                <span className="stepnum">
                  {done && !active ? <Check size={13} /> : id}
                </span>
                <Icon size={14} />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {err && (
          <div className="alert" role="alert">
            {err}
          </div>
        )}
        {notice && <div className="working okbanner">{notice}</div>}
        {busy && <div className="working">{busyMsg || "Working…"}</div>}

        {/* STEP 1: CREATE */}
        {step === 1 && (
          <div className="buildergrid">
            <div className="panel pad">
              <h2>Create a new model</h2>
              <p className="muted">
                Give it a name and we set up its workspace and preview endpoint.
              </p>
              <label>
                Model name
                <input
                  placeholder="e.g. Claims Policy Assistant"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                />
              </label>
              <label>
                New project name (optional)
                <input
                  placeholder={
                    "Leave blank to use " +
                    (space.projects.find((p) => p.id === project)?.name ||
                      "the current project")
                  }
                  value={projectName}
                  onChange={(e) => setProjectName(e.target.value)}
                />
              </label>
              <label>
                What will it know?
                <input
                  placeholder="e.g. Motor insurance claims policy and procedures"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                />
              </label>
              {domains.length > 0 && (
                <label>
                  Industry
                  <select
                    aria-label="Industry"
                    value={domain}
                    onChange={(e) => setDomain(e.target.value)}
                  >
                    {domains.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.label}
                      </option>
                    ))}
                  </select>
                  {domainHelp(domain)}
                </label>
              )}
              <label>
                Workflow
                <select
                  aria-label="Workflow mode"
                  value={workflowMode}
                  onChange={(e) =>
                    setWorkflowMode(e.target.value as "simple" | "governed")
                  }
                >
                  <option value="simple">
                    Simple: one-click build and preview (recommended)
                  </option>
                  <option value="governed">
                    Governed: reviewer approval before each build
                  </option>
                </select>
              </label>
              <label>
                Starter questions (optional, one per line)
                <textarea
                  className="code"
                  placeholder={
                    "What is the claim filing deadline?\nWhich documents are required?"
                  }
                  value={sampleQs}
                  onChange={(e) => setSampleQs(e.target.value)}
                />
              </label>
              <div className="actions">
                <button
                  className="primary"
                  disabled={busy || !modelName.trim()}
                  onClick={handleCreateModel}
                >
                  Create model
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>

            <div className="panel pad">
              <h2>Continue an existing model</h2>
              {activeModel ? (
                <>
                  <p className="muted">
                    You are working on <b>{activeModel.name}</b>. Use the model
                    picker at the top of the screen to switch models.
                  </p>
                  {domains.length > 0 && (
                    <label>
                      Industry
                      <select
                        aria-label="Model industry"
                        disabled={busy}
                        value={activeModel.domain || "general"}
                        onChange={(e) => changeDomain(e.target.value)}
                      >
                        {domains.map((d) => (
                          <option key={d.id} value={d.id}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                      {domainHelp(activeModel.domain || "general")}
                    </label>
                  )}
                  <div className="actions">
                    <button className="primary" onClick={() => setStep(2)}>
                      Continue with {activeModel.name}
                      <ArrowRight size={15} />
                    </button>
                  </div>
                  <p className="muted small">
                    To delete a model or a project, open{" "}
                    <button
                      className="textlink inline"
                      onClick={() => {
                        sessionStorage.setItem(
                          "lf-ops-tab",
                          "Projects & models",
                        );
                        go("Operations");
                      }}
                    >
                      Operations › Projects & models
                    </button>
                    .
                  </p>
                </>
              ) : (
                <p className="muted">
                  No model in this project yet. Create your first one.
                </p>
              )}
            </div>
          </div>
        )}

        {/* STEP 2: KNOWLEDGE — summary only, sources live on the Knowledge screen */}
        {step === 2 && (
          <div className="panel pad">
            <h2>
              Add knowledge{" "}
              <Tip text="Every document is converted to OKF (Open Knowledge Format) with verbatim quote anchoring and number and date checks." />
            </h2>
            <p className="muted">
              Upload documents or training datasets on the Knowledge screen.
              Come back here when at least one source is ready.
            </p>
            <div className="stats">
              <div>
                <small>Sources</small>
                <strong>{sources.length}</strong>
              </div>
              <div>
                <small>Ready</small>
                <strong>{readySources.length}</strong>
              </div>
              <div>
                <small>Fidelity warnings</small>
                <strong>{warnings}</strong>
              </div>
            </div>
            <p className="muted">
              <small>
                {okfStatus?.deepseek_configured
                  ? `OKF conversion: ${okfStatus.model}`
                  : "OKF conversion: local compiler (set DEEPSEEK_API_KEY to use DeepSeek)"}
              </small>
            </p>
            <div className="actions">
              <button
                className="primary"
                disabled={!mid}
                onClick={() => go("Knowledge")}
              >
                <BookOpen size={15} />
                {sources.length ? "Review sources" : "Add documents"}
              </button>
              {next(3, "Continue to Compile", readySources.length > 0)}
            </div>
          </div>
        )}

        {/* STEP 3: COMPILE */}
        {step === 3 && (
          <div className="panel pad">
            <h2>
              Compile knowledge{" "}
              <Tip text="Combines verified sources into a concept graph, typed rules, synthetic questions, an answer bank and automatic tests." />
            </h2>
            <p className="muted">
              Turns your ready sources into the structures the model reasons
              with.
            </p>
            <label className="checkrow">
              <input
                type="checkbox"
                checked={useTeacher && Boolean(okfStatus?.deepseek_configured)}
                disabled={!okfStatus?.deepseek_configured}
                onChange={(e) => setUseTeacher(e.target.checked)}
              />
              <span>
                Teacher enrichment: generate extra paraphrases, questions and
                synonyms at build time
                {okfStatus?.deepseek_configured
                  ? ""
                  : " (needs DEEPSEEK_API_KEY)"}
                . Never called at runtime.
              </span>
            </label>
            <div className="actions">
              <button
                className="primary"
                disabled={busy || !mid}
                onClick={handleCompile}
              >
                <Cpu size={15} />
                Compile knowledge
              </button>
              {compileReport && next(4, "Continue to Build & test")}
            </div>

            {compileReport && (
              <>
                <div className="stats">
                  {[
                    ["Concepts", compileReport.concepts ?? 0],
                    ["Rules", compileReport.rules ?? 0],
                    ["Synthetic questions", compileReport.questions ?? 0],
                    ["Goals", compileReport.goals ?? 0],
                    [
                      "Source anchored",
                      (compileReport.grounded_pct ?? 100) + "%",
                    ],
                    ["Auto tests", compileReport.auto_tests ?? 0],
                  ].map(([label, n]) => (
                    <div key={label}>
                      <small>{label}</small>
                      <strong>{n}</strong>
                    </div>
                  ))}
                </div>
                <p className="muted">
                  Sources compiled: {compileReport.sources_compiled}/
                  {compileReport.sources_total} · Teacher:{" "}
                  <code>{compileReport.teacher_status}</code> · Graph edges:{" "}
                  {compileReport.edges ?? 0}
                </p>
                {compileReport.warnings?.length > 0 && (
                  <div className="warnbox">
                    <b>
                      <AlertTriangle size={14} /> Warnings (
                      {compileReport.warnings.length})
                    </b>
                    {compileReport.warnings.map((w: Row, i: number) => (
                      <small key={i}>
                        {w.source ? `[${w.source}] ` : ""}
                        {w.section_id ? `(${w.section_id}) ` : ""}
                        {w.reason}
                      </small>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* STEP 4: BUILD & TEST */}
        {step === 4 && (
          <div className="panel pad">
            <h2>
              Build & test{" "}
              <Tip text="Trains the CPU intent classifiers and reranker, builds the hybrid search index, runs automatic evaluation, signs the .lkm archive and publishes a :preview endpoint." />
            </h2>
            <p className="muted">
              Produces a signed model build with a quality score and a live
              preview you can chat with.
            </p>
            {governed && (
              <div className="warnbox">
                <b>
                  <ShieldCheck size={14} /> Governed model
                </b>
                <small>
                  A reviewer must approve the current revision before it can be
                  built.{" "}
                  <button
                    className="textlink inline"
                    onClick={() => go("Rules & review")}
                  >
                    Open Rules & review
                  </button>
                </small>
              </div>
            )}
            <div className="actions">
              <button
                className="primary"
                disabled={busy || !mid}
                onClick={handleBuild}
              >
                <Hammer size={15} />
                Build model
              </button>
              {previewAlias && (
                <button
                  className="outline"
                  disabled={busy}
                  onClick={() => openPlayground(previewAlias)}
                >
                  <MessageSquare size={15} />
                  Test in Playground
                </button>
              )}
              {latestBuild && next(5, "Continue to Export")}
            </div>

            {scorecard && (
              <div className="scorecard">
                <div className="gradebox">
                  <span className="grade">{scorecard.grade}</span>
                  <div>
                    <strong>{scorecard.overall_score} / 100</strong>
                    <small>Quality score</small>
                  </div>
                </div>
                <div className="stats">
                  {[
                    [
                      `Intent accuracy (${scorecard.intent_total})`,
                      Math.round((scorecard.intent_accuracy || 0) * 100) + "%",
                    ],
                    [
                      `Retrieval recall@5 (${scorecard.retrieval_total})`,
                      Math.round((scorecard.retrieval_recall_at_5 || 0) * 100) +
                        "%",
                    ],
                    ["Retrieval MRR", scorecard.retrieval_mrr ?? 0],
                    [
                      "Groundedness",
                      Math.round((scorecard.groundedness || 0) * 100) + "%",
                    ],
                    [
                      "Rule boundary tests",
                      `${scorecard.functional_passed}/${scorecard.functional_total}`,
                    ],
                    ...(scorecard.unseen_question_total
                      ? [
                          [
                            `Unseen questions top-1 (${scorecard.unseen_question_total})`,
                            Math.round(
                              (scorecard.unseen_top1_accuracy || 0) * 100,
                            ) + "%",
                          ],
                          [
                            "Unseen questions recall@5",
                            Math.round(
                              (scorecard.unseen_recall_at_5 || 0) * 100,
                            ) + "%",
                          ],
                        ]
                      : []),
                    ["Preview", previewAlias ? "Live" : "—"],
                  ].map(([label, n]) => (
                    <div key={label}>
                      <small>{label}</small>
                      <strong>{n}</strong>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* STEP 5: EXPORT */}
        {step === 5 && (
          <div className="panel pad">
            <h2>
              Export & integrate{" "}
              <Tip text="The .lkm file holds the signed model, OKF knowledge, concept graph, CPU classifiers, search index, reranker and answer composer." />
            </h2>
            <p className="muted">
              Download the model as one portable file, or call it from your app
              with any OpenAI-compatible SDK. Create an API key in Operations →
              Access & keys.
            </p>
            {modelBuilds.length > 0 && (
              <label>
                Build
                <select
                  value={chosenBuild?.id || ""}
                  onChange={(e) => setExportBuild(e.target.value)}
                >
                  {modelBuilds.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.digest.slice(0, 12)} · {b.status}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <div className="actions">
              {chosenBuild && (
                <a
                  className="primary"
                  href={root + "/builds/" + chosenBuild.id + "/export"}
                  download={`${modelSlug}.lkm`}
                >
                  <Download size={15} />
                  Download {modelSlug}.lkm
                </a>
              )}
              {mid && (
                <a
                  className="outline"
                  href={root + "/models/" + mid + "/export-okf"}
                  download={`${modelSlug}-okf.zip`}
                >
                  <Download size={15} />
                  Download OKF pack (.zip)
                </a>
              )}
              {chosenBuild && (
                <span className="pill">
                  <CheckCircle2 size={13} /> Build{" "}
                  {chosenBuild.digest.slice(0, 12)} · {chosenBuild.status}
                </span>
              )}
            </div>
            {!latestBuild && (
              <p className="muted">Build the model in step 4 to export it.</p>
            )}

            <div className="tabs">
              {(
                [
                  ["python", "Python (OpenAI SDK)"],
                  ["curl", "cURL"],
                  ["cli", "Your own server (lkm)"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  className={snippetTab === k ? "sel" : ""}
                  onClick={() => setSnippetTab(k)}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <div className="copybox">
              <button
                className="outline copybtn"
                onClick={() => copySnippet(snippets[snippetTab])}
              >
                {copied ? <Check size={13} /> : <Copy size={13} />}
                {copied ? "Copied" : "Copy"}
              </button>
              <pre>{snippets[snippetTab]}</pre>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}
