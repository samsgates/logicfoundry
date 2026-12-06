"use client";
import { useEffect, useState } from "react";
import {
  Sparkles,
  Upload,
  FileText,
  Cpu,
  Hammer,
  MessageSquare,
  Download,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  ArrowRight,
  ThumbsUp,
  ThumbsDown,
  Copy,
  Check,
  Braces,
  Terminal,
  Save,
  Send,
} from "lucide-react";
import { api, json, root, waitJob, Row, Space } from "./client";

type Props = {
  space: Space;
  user: Row;
  project: string;
  mid: string;
  setMid: (id: string) => void;
  setProject: (id: string) => void;
  setAlias: (id: string) => void;
  openPlayground: (aliasId: string) => void;
  refresh: () => Promise<Space>;
};

type ChatTurn = {
  role: "user" | "assistant";
  text: string;
  query?: string;
  proof?: Row;
  rated?: "up" | "down";
};

const STEPS = [
  { id: 1, label: "Create", icon: Sparkles },
  { id: 2, label: "Knowledge", icon: Upload },
  { id: 3, label: "Compile", icon: Cpu },
  { id: 4, label: "Build", icon: Hammer },
  { id: 5, label: "Playground", icon: MessageSquare },
  { id: 6, label: "Export", icon: Download },
] as const;

export default function Builder({
  space,
  user,
  project,
  mid,
  setMid,
  setProject,
  setAlias,
  openPlayground,
  refresh,
}: Props) {
  const [step, setStep] = useState<number>(mid ? 2 : 1);
  const [busy, setBusy] = useState(false);
  const [busyMsg, setBusyMsg] = useState("");
  const [err, setErr] = useState("");
  const [notice, setNotice] = useState("");

  // Step 1 form
  const [modelName, setModelName] = useState("");
  const [projectName, setProjectName] = useState("");
  const [description, setDescription] = useState("");
  const [workflowMode, setWorkflowMode] = useState<"simple" | "governed">("simple");
  const [sampleQs, setSampleQs] = useState("");

  // Step 2 sources + OKF editor
  const [sources, setSources] = useState<Row[]>([]);
  const [okfStatus, setOkfStatus] = useState<Row | null>(null);
  const [selectedSrc, setSelectedSrc] = useState<string>("");
  const [okfDraft, setOkfDraft] = useState("");

  // Step 3 compile
  const [useTeacher, setUseTeacher] = useState(true);
  const [compileReport, setCompileReport] = useState<Row | null>(null);

  // Step 4 build & scorecard
  const [scorecard, setScorecard] = useState<Row | null>(null);

  // Step 5 embedded playground
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatCid, setChatCid] = useState("");
  const [jsonMode, setJsonMode] = useState(false);
  const [chatStyle, setChatStyle] = useState("normal");
  const [thinkMode, setThinkMode] = useState<"auto" | "fast" | "deep" | "off">("auto");
  const [prompts, setPrompts] = useState<string[]>([]);
  const [openTraceIdx, setOpenTraceIdx] = useState<number | null>(null);

  // Step 6 export snippets
  const [snippetTab, setSnippetTab] = useState<"cli" | "python" | "curl">("cli");
  const [copied, setCopied] = useState(false);

  const activeModel = space.models.find((m) => m.id === mid);
  const modelBuilds = space.builds.filter((b) => b.model === mid);
  const latestBuild = modelBuilds[0];
  const modelDeploys = space.deployments.filter((d) => d.model === mid);
  const previewAlias =
    modelDeploys.find((d) => d.environment === "preview")?.id ||
    modelDeploys[0]?.id ||
    "";

  const chosenSrc = sources.find((s) => s.id === selectedSrc);

  async function loadModelState(targetMid = mid) {
    try {
      const st = await json(root + "/okf/status");
      setOkfStatus(st);
    } catch {
      /* ignore */
    }
    if (!targetMid) {
      setSources([]);
      return;
    }
    try {
      const s = await json(root + "/models/" + targetMid + "/sources");
      setSources(s);
      if (s.length && !s.find((x: Row) => x.id === selectedSrc)) {
        setSelectedSrc(s[0].id);
        setOkfDraft(s[0].okf_markdown || "");
      }
    } catch {
      setSources([]);
    }
  }

  useEffect(() => {
    loadModelState(mid);
    const m = space.models.find((x) => x.id === mid);
    if (m?.compile_report) setCompileReport(m.compile_report);
    const b = space.builds.find((x) => x.model === mid);
    if (b?.scorecard) setScorecard(b.scorecard);
  }, [mid]);

  useEffect(() => {
    if (chosenSrc) {
      setOkfDraft(chosenSrc.okf_markdown || "");
    }
  }, [selectedSrc, sources]);

  useEffect(() => {
    if (previewAlias && step === 5) {
      json(root + "/models/" + previewAlias + "/capabilities")
        .then((c) => setPrompts(c.prompts || []))
        .catch(() => setPrompts([]));
    }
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
    await runAction("Creating project and model…", async () => {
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
      });
      await refresh();
      setProject(res.project.id);
      setMid(res.model.id);
      setCompileReport(null);
      setScorecard(null);
      setTurns([]);
      setChatCid("");
      setModelName("");
      setDescription("");
      setSampleQs("");
      setNotice(`Created "${res.model.name}" (${res.model.workflow_mode} mode).`);
      setStep(2);
    });
  }

  async function handleUpload(files: FileList | null) {
    if (!files || !files.length || !mid) return;
    await runAction("Extracting and converting to OKF via DeepSeek…", async () => {
      for (const f of Array.from(files)) {
        const fd = new FormData();
        fd.append("file", f);
        const u = await json(root + "/models/" + mid + "/sources", "POST", fd);
        if (u.job) await waitJob(u.job);
      }
      await refresh();
      await loadModelState(mid);
      setNotice("Knowledge sources converted to OKF v2.");
    });
  }

  async function handleSaveOkf() {
    if (!chosenSrc) return;
    await runAction("Saving and verifying OKF…", async () => {
      await json(root + "/sources/" + chosenSrc.id + "/okf", "PUT", {
        okf_markdown: okfDraft,
      });
      await loadModelState(mid);
      setNotice("OKF saved and re-verified.");
    });
  }

  async function handleReconvertOkf(sid: string) {
    await runAction("Converting source to OKF with DeepSeek…", async () => {
      const u = await json(root + "/sources/" + sid + "/convert-okf", "POST");
      if (u.job) await waitJob(u.job);
      await loadModelState(mid);
      setNotice("DeepSeek OKF conversion finished.");
    });
  }

  async function handleCompile() {
    if (!mid) return;
    await runAction(
      useTeacher && okfStatus?.deepseek_configured
        ? "Compiling OKF & running DeepSeek Teacher enrichment…"
        : "Compiling OKF knowledge graph, rules & answer bank…",
      async () => {
        const res = await json(root + "/models/" + mid + "/compile", "POST", {
          use_deepseek_teacher: useTeacher && Boolean(okfStatus?.deepseek_configured),
        });
        setCompileReport(res.report);
        await refresh();
        setNotice(
          `Compiled ${res.report.concepts} concepts, ${res.report.rules} rules, and ${res.report.questions} synthetic questions.`,
        );
      },
    );
  }

  async function handleQuickBuild() {
    if (!mid) return;
    await runAction(
      "Training CPU NLU & reranker, indexing & packaging signed .lkm…",
      async () => {
        const res = await json(root + "/models/" + mid + "/quick-build", "POST", {
          auto_preview: true,
        });
        const done = await waitJob(res.id);
        if (done.scorecard) setScorecard(done.scorecard);
        await refresh();
        setAlias(res.preview_alias);
        setTurns([]);
        setChatCid("");
        setNotice(
          `Build complete! Preview live at ${res.preview_alias} (Score: ${done.scorecard?.overall_score ?? "—"}/100).`,
        );
      },
    );
  }

  async function handleChatSend(text = chatInput) {
    if (!text.trim() || busy || !previewAlias) return;
    const q = text.trim();
    setChatInput("");
    setErr("");
    setBusy(true);
    setBusyMsg("Running LKM CPU pipeline…");
    const prior = turns;
    setTurns([...prior, { role: "user", text: q }]);
    try {
      const sysHints: Row[] = [];
      if (chatStyle === "concise")
        sysHints.push({ role: "system", content: "be concise" });
      else if (chatStyle === "detailed")
        sysHints.push({ role: "system", content: "be detailed" });
      else if (chatStyle === "bullets")
        sysHints.push({ role: "system", content: "use bullet points" });

      const payload: Row = {
        model: previewAlias,
        messages: [
          ...sysHints,
          ...prior.map((t) => ({ role: t.role, content: t.text })),
          { role: "user", content: q },
        ],
        thinking: thinkMode,
      };
      if (jsonMode) payload.response_format = { type: "json_object" };

      const r = await api(
        "/v1/chat/completions",
        "POST",
        payload,
        chatCid ? { "X-LKM-Conversation-ID": chatCid } : {},
      );
      const reply = r.data.choices[0].message.content || "";
      const traceId = r.headers.get("X-LKM-Trace-ID") || "";
      const nextCid = r.headers.get("X-LKM-Conversation-ID") || "";
      if (nextCid) setChatCid(nextCid);
      const pr = traceId ? await json(root + "/proofs/" + traceId) : undefined;
      const nextTurns: ChatTurn[] = [
        ...prior,
        { role: "user", text: q },
        { role: "assistant", text: reply, query: q, proof: pr },
      ];
      setTurns(nextTurns);
      setOpenTraceIdx(nextTurns.length - 1);
    } catch (e) {
      setErr((e as Error).message);
      setTurns(prior);
      setChatInput(q);
    } finally {
      setBusy(false);
      setBusyMsg("");
    }
  }

  async function handleFeedback(idx: number, rating: "up" | "down") {
    const t = turns[idx];
    if (!t || !mid || !t.query) return;
    try {
      const res = await json(root + "/models/" + mid + "/feedback", "POST", {
        query: t.query,
        answer: t.text,
        goal: t.proof?.result?.goal,
        output: t.proof?.result?.output,
        citations: t.proof?.result?.citations || [],
        facts: t.proof?.facts || {},
        rating,
      });
      setTurns((prev) =>
        prev.map((x, i) => (i === idx ? { ...x, rated: rating } : x)),
      );
      setNotice(
        res.added_example
          ? "Saved positive turn to the model's regression test suite."
          : "Feedback recorded.",
      );
    } catch (e) {
      setErr((e as Error).message);
    }
  }

  function copySnippet(text: string) {
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    });
  }

  const origin =
    typeof window !== "undefined" ? window.location.origin : "http://localhost:3000";
  const modelSlug = mid || "my-model";
  const activeAlias = previewAlias || `${modelSlug}:preview`;

  const snippets = {
    cli: `# Run your exported .lkm directly on CPU (zero DB, zero Docker, zero LLM)\npython -m logicfoundry.manage serve ${modelSlug}.lkm --port 8095\n\n# Query it with any OpenAI-compatible client:\ncurl -sS http://127.0.0.1:8095/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${modelSlug}","messages":[{"role":"user","content":"What policies do you cover?"}]}'`,
    python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${origin}/v1", api_key="<YOUR_LF_API_KEY>")\n\n# Natural text answer (grounded + cited)\nreply = client.chat.completions.create(\n    model="${activeAlias}",\n    messages=[{"role": "user", "content": "${prompts[0] || "Ask a domain question"}"}],\n)\nprint(reply.choices[0].message.content)\n\n# Structured JSON output (like LLM response_format)\njson_reply = client.chat.completions.create(\n    model="${activeAlias}",\n    messages=[{"role": "user", "content": "${prompts[0] || "Ask a domain question"}"}],\n    response_format={"type": "json_object"},\n)\nprint(json_reply.choices[0].message.content)`,
    curl: `curl -sS ${origin}/v1/chat/completions \\\n  -H "Authorization: Bearer \${LF_API_KEY}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${activeAlias}","messages":[{"role":"user","content":"${prompts[0] || "Ask a domain question"}"}],"response_format":{"type":"json_object"}}'`,
  };

  const stepDone = {
    1: Boolean(mid),
    2: sources.some((s) => s.status === "ready"),
    3: Boolean(compileReport || activeModel?.compile_report),
    4: Boolean(latestBuild),
    5: Boolean(previewAlias),
    6: Boolean(latestBuild),
  } as Record<number, boolean>;

  return (
    <main className="workscroll">
      <section className="work">
        <div className="worktitle">
          <div>
            <h1>Model Builder</h1>
            <p>
              Build a CPU-native Logical Knowledge Model in 6 simple steps — OKF
              structured via DeepSeek, compiled, trained and served with zero
              runtime LLM calls.
            </p>
          </div>
          {activeModel && (
            <div className="pillrow">
              <span className="pill">
                Model: <b>{activeModel.name}</b>
              </span>
              <span className="pill">
                {(activeModel.workflow_mode || "simple") === "simple"
                  ? "Simple mode"
                  : "Governed mode"}
              </span>
            </div>
          )}
        </div>

        {/* 6-step horizontal stepper */}
        <div className="stepper" role="tablist" aria-label="LKM build steps">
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
              <h2>1. Create a new LKM model</h2>
              <p className="muted">
                Give your model a name. We’ll set up its workspace, OKF pipeline,
                and preview endpoint automatically.
              </p>
              <label>
                Model name
                <input
                  placeholder="e.g. Warranty & Returns Assistant"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                />
              </label>
              <label>
                Project name (leave blank to use active project)
                <input
                  placeholder={
                    space.projects.find((p) => p.id === project)?.name ||
                    "e.g. Customer Operations"
                  }
                  value={projectName}
                  onChange={(e) => setProjectName(e.target.value)}
                />
              </label>
              <label>
                Short description
                <input
                  placeholder="What policies, manuals, or procedures will this LKM know?"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                />
              </label>
              <label>
                Workflow mode
                <select
                  value={workflowMode}
                  onChange={(e) =>
                    setWorkflowMode(e.target.value as "simple" | "governed")
                  }
                >
                  <option value="simple">
                    Simple mode (recommended — 1-click compile, build & preview)
                  </option>
                  <option value="governed">
                    Governed mode (dual reviewer sign-off & release gates)
                  </option>
                </select>
              </label>
              <label>
                Starter questions (optional, one per line)
                <textarea
                  className="code"
                  placeholder={"What is the return window?\nHow are urgent claims dispatched?"}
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
                  Create model & add knowledge
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>

            <div className="panel pad">
              <h2>Or continue an existing model</h2>
              <p className="muted">
                Select any model below to add OKF knowledge, recompile, rebuild,
                test, or export.
              </p>
              {space.models.map((m) => {
                const mb = space.builds.find((b) => b.model === m.id);
                return (
                  <button
                    key={m.id}
                    className={"listrow " + (m.id === mid ? "active-row" : "")}
                    onClick={() => {
                      setProject(m.project);
                      setMid(m.id);
                      setStep(2);
                    }}
                  >
                    <Cpu size={17} />
                    <span>
                      <b>{m.name}</b>
                      <small>
                        {m.id} · {m.workflow_mode || "governed"}
                        {mb?.scorecard
                          ? ` · Grade ${mb.scorecard.grade} (${mb.scorecard.overall_score}/100)`
                          : ""}
                      </small>
                    </span>
                    <ArrowRight size={14} />
                  </button>
                );
              })}
              {!space.models.length && (
                <p className="muted">No models yet. Create your first one on the left.</p>
              )}
            </div>
          </div>
        )}

        {/* STEP 2: ADD KNOWLEDGE (OKF) */}
        {step === 2 && (
          <>
            <div className="panel pad">
              <div className="row between">
                <div>
                  <h2>2. Add knowledge sources (converted to OKF v2)</h2>
                  <p className="muted">
                    Every document is parsed and converted into structured Open
                    Knowledge Format (OKF v2) with verbatim quote anchoring and
                    number/date fidelity checks.
                  </p>
                </div>
                <span className="pill">
                  {okfStatus?.deepseek_configured
                    ? `DeepSeek OKF active (${okfStatus.model})`
                    : "Local OKF compiler (set DEEPSEEK_API_KEY for DeepSeek)"}
                </span>
              </div>

              <label
                className="drop"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleUpload(e.dataTransfer.files);
                }}
              >
                <span className="tileicon">
                  <Upload size={20} />
                </span>
                <b>Drop documents here or browse</b>
                <small>
                  PDF (digital & scanned OCR) · DOC · DOCX · Markdown · TXT
                </small>
                <input
                  type="file"
                  multiple
                  disabled={busy || !mid}
                  accept=".pdf,.doc,.docx,.md,.txt"
                  onChange={(e) => handleUpload(e.target.files)}
                />
              </label>

              <div className="actions between">
                <span className="muted">
                  {sources.length} source(s) ·{" "}
                  {sources.filter((s) => s.status === "ready").length} verified OKF
                </span>
                <button
                  className="primary"
                  disabled={busy || !sources.some((s) => s.status === "ready")}
                  onClick={() => setStep(3)}
                >
                  Continue to Compile
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>

            {sources.length > 0 && (
              <div className="panel">
                {sources.map((s) => {
                  const ver = s.verification;
                  const warns = ver?.fidelity_warnings?.length || 0;
                  return (
                    <button
                      key={s.id}
                      className={
                        "listrow " + (selectedSrc === s.id ? "active-row" : "")
                      }
                      onClick={() => setSelectedSrc(s.id)}
                    >
                      <FileText size={17} />
                      <span>
                        <b>{s.name}</b>
                        <small>
                          {s.blocks?.length || 0} OKF sections ·{" "}
                          {s.okf_provider || "raw"}
                          {ver
                            ? ` · ${Math.round((ver.grounded_ratio || 0) * 100)}% anchored`
                            : ""}
                        </small>
                      </span>
                      <i>
                        {s.status === "okf_pending"
                          ? "OKF pending"
                          : warns > 0
                            ? `${warns} warning(s)`
                            : s.status === "ready"
                              ? "Passed evidence checks"
                              : s.status}
                      </i>
                    </button>
                  );
                })}
              </div>
            )}

            {chosenSrc && (
              <div className="panel pad">
                <div className="row between">
                  <h2>OKF Editor · {chosenSrc.name}</h2>
                  <div className="actions">
                    {okfStatus?.deepseek_configured && (
                      <button
                        className="outline"
                        disabled={busy}
                        onClick={() => handleReconvertOkf(chosenSrc.id)}
                      >
                        <RefreshCw size={14} />
                        {chosenSrc.status === "okf_pending"
                          ? "Retry DeepSeek OKF"
                          : "Re-convert via DeepSeek"}
                      </button>
                    )}
                    {chosenSrc.okf_markdown && (
                      <a
                        className="outline"
                        href={root + "/sources/" + chosenSrc.id + "/okf"}
                        download={
                          chosenSrc.name.replace(/\.[^.]+$/, "") + ".okf.md"
                        }
                      >
                        <Download size={14} />
                        .okf.md
                      </a>
                    )}
                    <button
                      className="primary"
                      disabled={busy || !okfDraft.trim()}
                      onClick={handleSaveOkf}
                    >
                      <Save size={14} />
                      Save OKF
                    </button>
                  </div>
                </div>
                {chosenSrc.okf_error && (
                  <div className="alert">
                    <span>DeepSeek OKF error: {chosenSrc.okf_error}</span>
                  </div>
                )}
                {chosenSrc.verification?.fidelity_warnings?.length > 0 && (
                  <div className="warnbox">
                    <b>
                      <AlertTriangle size={14} /> Fidelity check warnings
                    </b>
                    {chosenSrc.verification.fidelity_warnings.map(
                      (w: Row, i: number) => (
                        <small key={i}>
                          [{w.section_id}] {w.reason}
                        </small>
                      ),
                    )}
                  </div>
                )}
                <textarea
                  className="code tall okfedit"
                  aria-label="OKF Markdown editor"
                  value={okfDraft}
                  onChange={(e) => setOkfDraft(e.target.value)}
                  placeholder="---&#10;okf: 2&#10;type: policy&#10;---"
                />
              </div>
            )}
          </>
        )}

        {/* STEP 3: COMPILE */}
        {step === 3 && (
          <div className="panel pad">
            <h2>3. Compile knowledge into LKM structures</h2>
            <p className="muted">
              Combines all verified OKF sources into a unified concept graph,
              typed rule AST, doc2query synthetic questions, answer bank, rule
              explanation templates, and automatic evaluation tests.
            </p>
            <label className="checkrow">
              <input
                type="checkbox"
                checked={useTeacher && Boolean(okfStatus?.deepseek_configured)}
                disabled={!okfStatus?.deepseek_configured}
                onChange={(e) => setUseTeacher(e.target.checked)}
              />
              <span>
                Run DeepSeek build-time Teacher enrichment (generates extra goal
                paraphrases, doc2query questions, slot synonyms & explanation
                templates — cached, never called at runtime)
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
              {compileReport && (
                <button
                  className="outline"
                  disabled={busy}
                  onClick={() => setStep(4)}
                >
                  Continue to Build Model
                  <ArrowRight size={15} />
                </button>
              )}
            </div>

            {compileReport && (
              <>
                <div className="stats">
                  <div className="panel">
                    <strong>{compileReport.concepts ?? 0}</strong>
                    <small>OKF concepts</small>
                  </div>
                  <div className="panel">
                    <strong>{compileReport.rules ?? 0}</strong>
                    <small>Typed logic rules</small>
                  </div>
                  <div className="panel">
                    <strong>{compileReport.questions ?? 0}</strong>
                    <small>Synthetic questions</small>
                  </div>
                  <div className="panel">
                    <strong>{compileReport.goals ?? 0}</strong>
                    <small>Primary goals</small>
                  </div>
                  <div className="panel">
                    <strong>{compileReport.grounded_pct ?? 100}%</strong>
                    <small>Source anchored</small>
                  </div>
                  <div className="panel">
                    <strong>{compileReport.auto_tests ?? 0}</strong>
                    <small>Auto eval tests</small>
                  </div>
                </div>
                <p className="muted">
                  Sources compiled: {compileReport.sources_compiled}/
                  {compileReport.sources_total} · Teacher:{" "}
                  <code>{compileReport.teacher_status}</code> · Concept graph
                  edges: {compileReport.edges ?? 0}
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

        {/* STEP 4: BUILD MODEL */}
        {step === 4 && (
          <div className="panel pad">
            <h2>4. Build & train CPU LKM artifact</h2>
            <p className="muted">
              Trains deterministic CPU dialogue-act and intent classifiers,
              builds the hybrid BM25F + doc2query + TF-IDF index and learned
              reranker, runs automatic evaluation, signs the <code>.lkm</code>{" "}
              v2 archive, and publishes a live <code>:preview</code> endpoint.
            </p>
            <div className="actions">
              <button
                className="primary"
                disabled={busy || !mid}
                onClick={handleQuickBuild}
              >
                <Hammer size={15} />
                Build LKM model
              </button>
              {previewAlias && (
                <button
                  className="outline"
                  disabled={busy}
                  onClick={() => setStep(5)}
                >
                  Test in Playground
                  <ArrowRight size={15} />
                </button>
              )}
            </div>

            {scorecard && (
              <div className="scorecard">
                <div className="gradebox">
                  <span className="grade">{scorecard.grade}</span>
                  <div>
                    <strong>{scorecard.overall_score} / 100</strong>
                    <small>LKM Quality Score</small>
                  </div>
                </div>
                <div className="stats">
                  <div className="panel">
                    <strong>
                      {Math.round((scorecard.intent_accuracy || 0) * 100)}%
                    </strong>
                    <small>Intent accuracy ({scorecard.intent_total})</small>
                  </div>
                  <div className="panel">
                    <strong>
                      {Math.round((scorecard.retrieval_recall_at_5 || 0) * 100)}%
                    </strong>
                    <small>
                      Retrieval Recall@5 ({scorecard.retrieval_total})
                    </small>
                  </div>
                  <div className="panel">
                    <strong>{scorecard.retrieval_mrr ?? 0}</strong>
                    <small>Retrieval MRR</small>
                  </div>
                  <div className="panel">
                    <strong>
                      {Math.round((scorecard.groundedness || 0) * 100)}%
                    </strong>
                    <small>Groundedness</small>
                  </div>
                  <div className="panel">
                    <strong>
                      {scorecard.functional_passed}/{scorecard.functional_total}
                    </strong>
                    <small>Rule boundary tests</small>
                  </div>
                  <div className="panel">
                    <strong>{previewAlias ? "Live" : "—"}</strong>
                    <small>{previewAlias || "No preview alias"}</small>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* STEP 5: TEST PLAYGROUND */}
        {step === 5 && (
          <div className="panel pad">
            <div className="row between">
              <div>
                <h2>5. Test Playground · {previewAlias || "Build first"}</h2>
                <p className="muted">
                  Ask natural questions, follow-ups, &ldquo;what if&rdquo;
                  scenarios, or test structured JSON output. Every turn runs
                  100% on CPU with full NLU, retrieval, and citation tracing.
                </p>
              </div>
              <div className="actions">
                {previewAlias && (
                  <button
                    className="outline"
                    onClick={() => openPlayground(previewAlias)}
                  >
                    Open full Playground
                  </button>
                )}
                <button
                  className="primary"
                  disabled={!latestBuild}
                  onClick={() => setStep(6)}
                >
                  Continue to Export
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>

            {!previewAlias ? (
              <p className="muted">
                Build the model in Step 4 first to launch its live preview.
              </p>
            ) : (
              <>
                <div className="modebar">
                  <button
                    className={"pillbtn " + (!jsonMode ? "active" : "")}
                    onClick={() => setJsonMode(false)}
                  >
                    Natural Text
                  </button>
                  <button
                    className={"pillbtn " + (jsonMode ? "active" : "")}
                    onClick={() => setJsonMode(true)}
                  >
                    <Braces size={13} />
                    Structured JSON
                  </button>
                  <select
                    aria-label="Response style"
                    value={chatStyle}
                    onChange={(e) => setChatStyle(e.target.value)}
                  >
                    <option value="normal">Style: Normal</option>
                    <option value="concise">Style: Concise</option>
                    <option value="detailed">Style: Detailed</option>
                    <option value="bullets">Style: Bullet points</option>
                  </select>
                  <select
                    aria-label="Thinking mode"
                    value={thinkMode}
                    onChange={(e) =>
                      setThinkMode(
                        e.target.value as "auto" | "fast" | "deep" | "off",
                      )
                    }
                  >
                    <option value="auto">SLM + LKM: Auto</option>
                    <option value="fast">SLM + LKM: Fast</option>
                    <option value="deep">SLM + LKM: Deep Think</option>
                    <option value="off">LKM Only (No SLM)</option>
                  </select>
                  <button
                    className="outline"
                    onClick={() => {
                      setTurns([]);
                      setChatCid("");
                      setOpenTraceIdx(null);
                    }}
                  >
                    Reset chat
                  </button>
                </div>

                {prompts.length > 0 && turns.length === 0 && (
                  <div className="chiprow">
                    {prompts.map((p, i) => (
                      <button
                        key={i}
                        className="chip"
                        onClick={() => handleChatSend(p)}
                      >
                        {p}
                      </button>
                    ))}
                  </div>
                )}

                <div className="minichat">
                  {turns.map((t, i) => {
                    const pipe = t.proof?.result?.pipeline;
                    return (
                      <div key={i} className={"miniturn " + t.role}>
                        <div className="minibubble">
                          {jsonMode && t.role === "assistant" ? (
                            <pre>{t.text}</pre>
                          ) : (
                            <p style={{ whiteSpace: "pre-wrap", margin: 0 }}>
                              {t.text}
                            </p>
                          )}
                          {t.role === "assistant" && (
                            <div className="feedbackrow">
                              <button
                                className={
                                  "iconbtn " + (t.rated === "up" ? "on" : "")
                                }
                                title="Good answer (save to test suite)"
                                onClick={() => handleFeedback(i, "up")}
                              >
                                <ThumbsUp size={13} />
                              </button>
                              <button
                                className={
                                  "iconbtn " + (t.rated === "down" ? "on" : "")
                                }
                                title="Flag answer"
                                onClick={() => handleFeedback(i, "down")}
                              >
                                <ThumbsDown size={13} />
                              </button>
                              {t.proof && (
                                <button
                                  className="textlink"
                                  onClick={() =>
                                    setOpenTraceIdx(openTraceIdx === i ? null : i)
                                  }
                                >
                                  {openTraceIdx === i
                                    ? "Hide pipeline trace"
                                    : "Inspect NLU · RAG · Proof"}
                                </button>
                              )}
                            </div>
                          )}
                          {openTraceIdx === i && pipe && (
                            <div className="pipegrid">
                              {pipe.nlu && (
                                <div className="pipecard">
                                  <b>NLU Understanding</b>
                                  <small>
                                    Act: <code>{pipe.nlu.dialogue_act}</code> (
                                    {Math.round(
                                      (pipe.nlu.act_confidence || 0) * 100,
                                    )}
                                    %)
                                  </small>
                                  <small>
                                    Route: <code>{pipe.nlu.route}</code>
                                    {pipe.nlu.goal
                                      ? ` → ${pipe.nlu.goal}`
                                      : ""}
                                  </small>
                                  {pipe.nlu.new_slots &&
                                    Object.keys(pipe.nlu.new_slots).length >
                                      0 && (
                                      <small>
                                        Slots:{" "}
                                        <code>
                                          {JSON.stringify(pipe.nlu.new_slots)}
                                        </code>
                                      </small>
                                    )}
                                </div>
                              )}
                              {pipe.retrieval && (
                                <div className="pipecard">
                                  <b>Hybrid RAG + Reranker</b>
                                  <small>
                                    Top score: {pipe.retrieval.top_score} (min{" "}
                                    {pipe.retrieval.threshold})
                                  </small>
                                  {(pipe.retrieval.candidates || [])
                                    .slice(0, 3)
                                    .map((c: Row) => (
                                      <small key={c.id}>
                                        {c.title} [{c.id}] · {c.score}
                                      </small>
                                    ))}
                                </div>
                              )}
                              {pipe.composition && (
                                <div className="pipecard">
                                  <b>Composer</b>
                                  <small>
                                    Frame: <code>{pipe.composition.frame}</code>{" "}
                                    · Style:{" "}
                                    <code>{pipe.composition.style}</code>
                                  </small>
                                  {(pipe.composition.reasons || []).map(
                                    (r: string, ri: number) => (
                                      <small key={ri}>{r}</small>
                                    ),
                                  )}
                                </div>
                              )}
                              {pipe.thinking && (
                                <div className="pipecard">
                                  <b>SLM · {pipe.thinking.model}</b>
                                  <small>
                                    Stages:{" "}
                                    <code>
                                      {pipe.thinking.stages?.length
                                        ? pipe.thinking.stages.join(" → ")
                                        : pipe.thinking.skipped_reason ||
                                          "deterministic"}
                                    </code>
                                  </small>
                                  {pipe.thinking.slm_ms > 0 && (
                                    <small>
                                      {pipe.thinking.slm_ms} ms
                                      {pipe.thinking.tokens_per_sec
                                        ? ` · ${pipe.thinking.tokens_per_sec} tok/s`
                                        : ""}
                                    </small>
                                  )}
                                  {pipe.thinking.fidelity_verified !==
                                    undefined && (
                                    <small>
                                      Fidelity:{" "}
                                      {pipe.thinking.fidelity_verified
                                        ? "Passed evidence checks"
                                        : "Fallback to LKM"}
                                    </small>
                                  )}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}
                  {turns.length === 0 && (
                    <p className="muted">
                      Send a message below or click a starter question above.
                    </p>
                  )}
                </div>

                <div className="minicompose">
                  <input
                    placeholder="Ask your LKM anything in its domain…"
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        handleChatSend();
                      }
                    }}
                  />
                  <button
                    className="primary"
                    disabled={busy || !chatInput.trim()}
                    onClick={() => handleChatSend()}
                  >
                    <Send size={14} />
                    Send
                  </button>
                </div>
              </>
            )}
          </div>
        )}

        {/* STEP 6: EXPORT MODEL */}
        {step === 6 && (
          <div className="panel pad">
            <h2>6. Export & run your LKM anywhere</h2>
            <p className="muted">
              Your compiled <code>.lkm</code> package contains the signed model,
              OKF knowledge, concept graph, CPU NLU classifiers, hybrid search
              index, learned reranker, and answer composer in one portable file.
            </p>
            <div className="actions">
              {latestBuild && (
                <a
                  className="primary"
                  href={root + "/builds/" + latestBuild.id + "/export"}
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
              {latestBuild && (
                <span className="pill">
                  <CheckCircle2 size={13} /> Build{" "}
                  {latestBuild.digest.slice(0, 12)} · {latestBuild.status}
                </span>
              )}
            </div>

            <div className="tabs">
              {(
                [
                  ["cli", "Standalone CPU Server"],
                  ["python", "OpenAI Python SDK"],
                  ["curl", "cURL"],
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
