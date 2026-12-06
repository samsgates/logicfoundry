"use client";
import { useState, useEffect, useRef } from "react";
import {
  Layers3,
  SquarePen,
  PanelLeftClose,
  PanelLeftOpen,
  MessageSquare,
  BookOpen,
  Boxes,
  FlaskConical,
  History,
  Workflow,
  ChevronDown,
  ArrowUp,
  ArrowUpRight,
  Waypoints,
  BookOpenText,
  GitBranch,
  Sun,
  Moon,
  Activity,
  SlidersHorizontal,
  Braces,
  Menu,
  X,
  Check,
  FileText,
  Terminal,
  LoaderCircle,
  Sparkles,
  ThumbsUp,
  ThumbsDown,
} from "lucide-react";
import { api, json, root, Row, Space } from "./client";
import Workbench from "./workbench";
import Builder from "./builder";
import { retrieveEvidence } from "./sdk";
import { HelpButton } from "./guide";
const navGroups = [
  { label: "Use", items: [["Playground", MessageSquare]] },
  {
    label: "Build",
    items: [
      ["Model Builder", Sparkles],
      ["Knowledge", BookOpen],
      ["Rules & review", Boxes],
      ["Evaluations", FlaskConical],
    ],
  },
  {
    label: "Ship",
    items: [
      ["Deployments", GitBranch],
      ["Operations", Activity],
    ],
  },
] as const;
const STYLE_HINTS: Record<string, string> = {
  concise: "be concise",
  detailed: "be detailed",
  bullets: "use bullet points",
};
const cards = [
  {
    title: "Look up a policy",
    text: "What is the standard notice window?",
    icon: BookOpenText,
  },
  {
    title: "Evaluate a case",
    text: "Does C-1042 go to standard intake?",
    icon: Workflow,
  },
  {
    title: "Find evidence",
    text: "Find the verified portal outage clause",
    icon: Waypoints,
  },
];
type Turn = {
  role: "user" | "assistant";
  text: string;
  query?: string;
  trace?: string;
  proof?: Row;
  rated?: "up" | "down";
};
function Mark({ large = false }: { large?: boolean }) {
  return (
    <span className={"mark " + (large ? "large" : "")}>
      <Layers3 size={large ? 41 : 22} strokeWidth={large ? 1.45 : 1.8} />
    </span>
  );
}
export default function Home() {
  const [user, U] = useState<Row | null>(null),
    [space, S] = useState<Space>({
      projects: [],
      models: [],
      deployments: [],
      jobs: [],
      builds: [],
    }),
    [page, P] = useState("Playground"),
    [dark, D] = useState(true),
    [fold, F] = useState(false),
    [phone, M] = useState(false),
    [alias, A] = useState("equipment-intake:staging"),
    [mid, MI] = useState("equipment-intake"),
    [project, PR] = useState("lab"),
    [input, I] = useState(""),
    [turns, T] = useState<Turn[]>([]),
    [busy, B] = useState(false),
    [error, E] = useState(""),
    [inspector, IN] = useState(false),
    [proof, PF] = useState<Row | null>(null),
    [history, H] = useState<Row[]>([]),
    [cid, C] = useState(""),
    [roleBox, RB] = useState(false),
    [loading, L] = useState(true);
  const [customPrompts, CP] = useState<string[]>([]),
    [jsonOut, JO] = useState(false),
    [thinkMode, TM] = useState<"auto" | "fast" | "deep" | "off">("auto"),
    [thinkStatus, TS] = useState<Row | null>(null),
    [chatStyle, CS] = useState("normal"),
    [builderStep, BS] = useState(1);
  useEffect(() => {
    if (user)
      json(root + "/thinking/status")
        .then((v) => TS(v))
        .catch(() => TS(null));
  }, [user, page]);
  useEffect(() => {
    if (alias && user)
      json(root + "/models/" + alias + "/capabilities")
        .then((v) => CP(v.prompts || []))
        .catch(() => CP([]));
  }, [alias, user]);
  const projectModels = space.models.filter((m) => m.project === project);
  const bottom = useRef<HTMLDivElement>(null),
    box = useRef<HTMLTextAreaElement>(null);
  async function refresh() {
    const w = await json(root + "/workspace");
    S(w);
    return w as Space;
  }
  async function setUser(u: Row) {
    sessionStorage.setItem("lf-csrf", u.csrf || "");
    U(u);
    const w = await refresh();
    if (!w.projects.find((x) => x.id === project)) {
      PR(w.projects[0]?.id || "");
      MI(w.models[0]?.id || "");
      A(w.deployments[0]?.id || "");
    }
  }
  async function login(role = "author") {
    await setUser(await json("/auth/demo", "POST", { role }));
    T([]);
    C("");
    PF(null);
    H([]);
    RB(false);
    E("");
  }
  useEffect(() => {
    const theme = localStorage.getItem("lf-theme") || "dark";
    D(theme === "dark");
    document.documentElement.dataset.theme = theme;
    (async () => {
      try {
        await setUser(await json("/auth/me"));
      } catch {
        try {
          await login();
        } catch {
          U(null);
        }
      } finally {
        L(false);
      }
    })();
  }, []);
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns, busy]);
  function theme() {
    const t = dark ? "light" : "dark";
    D(!dark);
    document.documentElement.dataset.theme = t;
    localStorage.setItem("lf-theme", t);
  }
  function newChat() {
    T([]);
    C("");
    PF(null);
    I("");
    E("");
    P("Playground");
    M(false);
    box.current?.focus();
  }
  async function send(text = input, search = false) {
    if (!text.trim() || busy || !alias) return;
    E("");
    I("");
    B(true);
    const prior = turns;
    T([...prior, { role: "user", text }]);
    try {
      let answer: string,
        trace = "",
        pr: Row | undefined;
      let nextcid = cid;
      if (search || /^find (the |evidence|a passage)/i.test(text)) {
        const out = await retrieveEvidence({
          model: alias,
          query: text,
          limit: 8,
        });
        answer = out.passages.length
          ? out.passages
              .map((b: Row) => b.text + "  [" + b.id + "]")
              .join("\n\n")
          : "No matching passages were found.";
        pr = { passages: out.passages };
      } else {
        const payload: Row = {
          model: alias,
          messages: [
            ...(STYLE_HINTS[chatStyle]
              ? [{ role: "system", content: STYLE_HINTS[chatStyle] }]
              : []),
            ...prior.map((x) => ({ role: x.role, content: x.text })),
            { role: "user", content: text },
          ],
          thinking: thinkMode,
        };
        if (jsonOut) payload.response_format = { type: "json_object" };
        const r = await api(
          "/v1/chat/completions",
          "POST",
          payload,
          cid ? { "X-LKM-Conversation-ID": cid } : {},
        );
        answer = r.data.choices[0].message.content;
        trace = r.headers.get("X-LKM-Trace-ID") || "";
        nextcid = r.headers.get("X-LKM-Conversation-ID") || "";
        C(nextcid);
        if (trace) pr = await json(root + "/proofs/" + trace);
      }
      const next: Turn[] = [
        ...prior,
        { role: "user", text },
        { role: "assistant", text: answer, query: text, trace, proof: pr },
      ];
      T(next);
      PF(pr || null);
      H((prev) =>
        [
          {
            key: nextcid || text,
            title: prior[0]?.text || text,
            turns: next,
            alias,
            cid: nextcid,
          },
          ...prev.filter((x) => x.key !== (nextcid || text)),
        ].slice(0, 8),
      );
    } catch (e) {
      E((e as Error).message);
      T(prior);
      I(text);
    } finally {
      B(false);
    }
  }
  async function rateTurn(idx: number, rating: "up" | "down") {
    const t = turns[idx];
    const dep = space.deployments.find((d) => d.id === alias);
    const targetMid = dep?.model || mid;
    if (!t || !targetMid || !t.query) return;
    try {
      await json(root + "/models/" + targetMid + "/feedback", "POST", {
        query: t.query,
        answer: t.text,
        goal: t.proof?.result?.goal,
        output: t.proof?.result?.output,
        citations: t.proof?.result?.citations || [],
        facts: t.proof?.facts || {},
        rating,
      });
      T((prev) =>
        prev.map((x, i) => (i === idx ? { ...x, rated: rating } : x)),
      );
    } catch (e) {
      E((e as Error).message);
    }
  }
  function go(name: string) {
    P(name);
    M(false);
    E("");
  }
  function toBuilder(step: number) {
    BS(step);
    go("Model Builder");
  }
  async function onDeleted(kind: "model" | "project", id: string) {
    const w = await refresh();
    if (kind === "project" && id === project) {
      const next = w.projects[0]?.id || "";
      PR(next);
      MI(w.models.find((m) => m.project === next)?.id || "");
      A(w.deployments.find((d) => d.project === next)?.id || "");
    } else if (kind === "model" && id === mid) {
      MI(w.models.find((m) => m.project === project)?.id || "");
    }
    if (!w.deployments.some((d) => d.id === alias))
      A(w.deployments.find((d) => d.project === project)?.id || "");
    H((prev) =>
      prev.filter((h) => w.deployments.some((d) => d.id === h.alias)),
    );
  }
  function changeProject(id: string) {
    PR(id);
    MI(space.models.find((m) => m.project === id)?.id || "");
    A(space.deployments.find((m) => m.project === id)?.id || "");
    newChat();
  }
  if (loading)
    return (
      <main className="login">
        <Mark large />
        <p>Opening workspace…</p>
      </main>
    );
  if (!user)
    return (
      <main className="login">
        <Mark large />
        <h1>LogicFoundry</h1>
        <p>Sign in to your model workspace.</p>
        <a className="primary" href="/auth/oidc/start">
          Sign in with your organization
        </a>
      </main>
    );
  return (
    <div
      className={"app " + (fold ? "fold " : "") + (phone ? "show-side" : "")}
    >
      {phone && (
        <button
          className="scrim"
          aria-label="Close menu"
          onClick={() => M(false)}
        />
      )}
      <aside className="side">
        <div className="brand">
          <Mark />
          <strong>LogicFoundry</strong>
          <button
            className="icon sidecollapse"
            onClick={() => F(true)}
            aria-label="Collapse sidebar"
          >
            <PanelLeftClose size={17} />
          </button>
        </div>
        <button className="newchat" onClick={newChat}>
          <SquarePen size={16} />
          New chat
        </button>
        <nav>
          {navGroups.map((g) => (
            <div key={g.label}>
              <div className="navlabel">{g.label}</div>
              {g.items.map(([name, Icon]) => (
                <button
                  key={name}
                  className={page === name ? "nav active" : "nav"}
                  aria-current={page === name ? "page" : undefined}
                  onClick={() => {
                    if (name === "Model Builder") BS(mid ? 2 : 1);
                    go(name);
                  }}
                >
                  <Icon size={17} />
                  {name}
                </button>
              ))}
            </div>
          ))}
        </nav>
        {history.length > 0 && (
          <>
            <div className="navlabel">Recent chats</div>
            <div className="recent">
              {history.map((h) => (
                <button
                  key={h.key}
                  onClick={() => {
                    T(h.turns);
                    C(h.cid);
                    A(h.alias);
                    P("Playground");
                    PF(h.turns.at(-1)?.proof || null);
                  }}
                >
                  <History size={13} />
                  {h.title}
                </button>
              ))}
            </div>
          </>
        )}
        <div className="sidefoot">
          <button className="profile" onClick={() => RB(!roleBox)}>
            <span className="avatar">
              {user.actor.slice(0, 1).toUpperCase()}
            </span>
            <span>
              <b>{user.actor}</b>
              <small>{user.role}</small>
            </span>
            <ChevronDown size={15} />
          </button>
          {roleBox && (
            <div className="profilemenu">
              {user.demo && (
                <label>
                  Demo identity
                  <select
                    defaultValue={user.role}
                    onChange={(e) =>
                      login(e.target.value).catch((e) => E(e.message))
                    }
                  >
                    {[
                      "author",
                      "reviewer",
                      "operator",
                      "developer",
                      "auditor",
                      "admin",
                    ].map((k) => (
                      <option key={k}>{k}</option>
                    ))}
                  </select>
                </label>
              )}
              <button
                onClick={async () => {
                  await json("/auth/logout", "POST");
                  U(null);
                  T([]);
                  H([]);
                }}
              >
                Sign out
              </button>
            </div>
          )}
        </div>
      </aside>
      <div className="main">
        <header>
          <button
            className="icon mobile"
            onClick={() => M(true)}
            aria-label="Open navigation"
          >
            <Menu size={19} />
          </button>
          {fold && (
            <button
              className="icon"
              onClick={() => F(false)}
              aria-label="Expand sidebar"
            >
              <PanelLeftOpen size={18} />
            </button>
          )}
          <div className="crumb">
            <span>Workspace</span>
            <span>/</span>
            <b>{page}</b>
          </div>
          <div className="headtools">
            <label className="headpick" title="Project">
              <small>Project</small>
              <select
                className="project-select"
                aria-label="Project"
                value={project}
                onChange={(e) => changeProject(e.target.value)}
              >
                {space.projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
            {page !== "Playground" && page !== "Operations" && (
              <label className="headpick" title="Model">
                <small>Model</small>
                <select
                  className="project-select"
                  aria-label="Model"
                  value={mid}
                  onChange={(e) => MI(e.target.value)}
                >
                  {!projectModels.length && <option value="">No models</option>}
                  {projectModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <HelpButton page={page} />
            <button
              className="icon"
              aria-label="Toggle theme"
              title="Toggle theme"
              onClick={theme}
            >
              {dark ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            {page === "Playground" && (
              <button
                className={"outline inspect " + (inspector ? "on" : "")}
                onClick={() => IN(!inspector)}
                title="Show the evidence and rules behind the latest answer"
              >
                <SlidersHorizontal size={14} />
                Inspect
              </button>
            )}
          </div>
        </header>
        {error && (
          <div className="alert" role="alert">
            {error}
            <button className="icon" onClick={() => E("")}>
              <X size={14} />
            </button>
          </div>
        )}
        {page === "Playground" ? (
          <div className="play">
            <div className="chatpane">
              <div className="modelbar">
                <span className="dot" />
                <select
                  aria-label="Deployed model"
                  value={alias}
                  onChange={(e) => {
                    newChat();
                    A(e.target.value);
                  }}
                >
                  {space.deployments
                    .filter((a) => a.project === project)
                    .map((a) => (
                      <option key={a.id} value={a.id}>
                        {space.models.find((m) => m.id === a.model)?.name ||
                          a.model}{" "}
                        · {a.environment}
                      </option>
                    ))}
                </select>
                {thinkStatus && (
                  <span
                    className="pill"
                    style={{ marginLeft: "auto" }}
                    title={
                      thinkStatus.live
                        ? `llama.cpp active at ${thinkStatus.url} (${thinkStatus.quant}, ${thinkStatus.threads} CPU threads)`
                        : `SLM offline — run 'make thinking-setup' to enable ${thinkStatus.configured_model}`
                    }
                  >
                    <span
                      className="dot"
                      style={{
                        background: thinkStatus.live
                          ? "var(--mint)"
                          : "var(--dim)",
                      }}
                    />
                    {thinkStatus.live
                      ? `SLM + LKM · ${thinkStatus.configured_model}`
                      : `LKM CPU (${thinkStatus.configured_model} offline)`}
                  </span>
                )}
              </div>
              <div className={"scroll " + (!turns.length ? "empty" : "")}>
                {!turns.length ? (
                  <div className="welcome">
                    <Mark large />
                    <h1>What would you like to know?</h1>
                    <p>
                      Ask your model a question, look up a source, or work
                      through a case.
                    </p>
                    <div className="suggestions">
                      {(alias.startsWith("equipment-intake")
                        ? cards
                        : !alias.startsWith("equipment-loans")
                          ? customPrompts.slice(0, 3).map((text) => ({
                              title: "Ask the model",
                              text,
                              icon: MessageSquare,
                            }))
                          : [
                              {
                                title: "Explore this model",
                                text: "What is the maximum loan period?",
                                icon: BookOpenText,
                              },
                              {
                                title: "Check a decision",
                                text: "Can I borrow equipment?",
                                icon: Workflow,
                              },
                              {
                                title: "Find a checklist",
                                text: "Which documents do I need?",
                                icon: FileText,
                              },
                            ]
                      ).map((c, i) => (
                        <button
                          key={`${c.title}-${i}`}
                          onClick={() =>
                            send(
                              c.text,
                              alias.startsWith("equipment-intake") && i === 2,
                            )
                          }
                        >
                          <span className={"tileicon c" + i}>
                            <c.icon size={17} />
                          </span>
                          <strong>{c.title}</strong>
                          <small>{c.text}</small>
                          <ArrowUpRight className="go" size={13} />
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  <article className="thread">
                    {turns.map((t, i) => (
                      <div key={i} className={"turn " + t.role}>
                        {t.role === "assistant" && <Mark />}
                        <div>
                          <p style={{ whiteSpace: "pre-wrap" }}>{t.text}</p>
                          {t.role === "assistant" && (
                            <div className="feedbackrow">
                              {t.proof && (
                                <button
                                  className="textlink"
                                  onClick={() => {
                                    PF(t.proof!);
                                    IN(true);
                                  }}
                                >
                                  <GitBranch size={13} />
                                  View evidence
                                </button>
                              )}
                              {t.query && (
                                <>
                                  <button
                                    className={
                                      "iconbtn " +
                                      (t.rated === "up" ? "on" : "")
                                    }
                                    aria-label="Helpful answer"
                                    title="Save as good test case"
                                    onClick={() => rateTurn(i, "up")}
                                  >
                                    <ThumbsUp size={13} />
                                  </button>
                                  <button
                                    className={
                                      "iconbtn " +
                                      (t.rated === "down" ? "on" : "")
                                    }
                                    aria-label="Flag answer"
                                    title="Flag answer for review"
                                    onClick={() => rateTurn(i, "down")}
                                  >
                                    <ThumbsDown size={13} />
                                  </button>
                                </>
                              )}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                    {busy && <p className="muted">Evaluating…</p>}
                    <div ref={bottom} />
                  </article>
                )}
              </div>
              <div className="composewrap">
                <div className="composer">
                  <textarea
                    ref={box}
                    value={input}
                    onChange={(e) => I(e.target.value)}
                    placeholder="Ask your knowledge model…"
                    aria-label="Message"
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        send();
                      }
                    }}
                  />
                  <div className="composetools">
                    <div className="row" style={{ gap: 6 }}>
                      <button
                        className={"plain " + (jsonOut ? "on" : "")}
                        onClick={() => JO(!jsonOut)}
                        title="Switch between a text answer and structured JSON output"
                      >
                        <Braces size={14} />
                        {jsonOut ? "JSON" : "Text"}
                      </button>
                      <select
                        aria-label="Thinking mode"
                        title="Auto: system decides. Fast/Deep: SLM reasoning depth. LKM only: no SLM."
                        className="plain"
                        style={{ padding: "4px 6px" }}
                        value={thinkMode}
                        onChange={(e) =>
                          TM(e.target.value as "auto" | "fast" | "deep" | "off")
                        }
                      >
                        <option value="auto">Think: Auto</option>
                        <option value="fast">Think: Fast</option>
                        <option value="deep">Think: Deep</option>
                        <option value="off">LKM only</option>
                      </select>
                      <select
                        aria-label="Answer style"
                        className="plain"
                        style={{ padding: "4px 6px" }}
                        value={chatStyle}
                        onChange={(e) => CS(e.target.value)}
                      >
                        <option value="normal">Style: Normal</option>
                        <option value="concise">Style: Concise</option>
                        <option value="detailed">Style: Detailed</option>
                        <option value="bullets">Style: Bullets</option>
                      </select>
                    </div>
                    <button
                      className="send"
                      disabled={!input.trim() || busy || !alias}
                      aria-label="Send message"
                      onClick={() => send()}
                    >
                      {busy ? (
                        <LoaderCircle size={17} />
                      ) : (
                        <ArrowUp size={18} />
                      )}
                    </button>
                  </div>
                </div>
                <small className="hint">
                  Answers use the deployed model’s rules and source evidence.
                </small>
              </div>
            </div>
            {inspector && (
              <aside className="inspector">
                <div className="row">
                  <strong>Evidence inspector</strong>
                  <button
                    className="icon"
                    aria-label="Close inspector"
                    onClick={() => IN(false)}
                  >
                    <X size={16} />
                  </button>
                </div>
                {proof ? (
                  <>
                    {proof.result?.pipeline && (
                      <div className="pipegrid single">
                        {proof.result.pipeline.nlu && (
                          <div className="pipecard">
                            <b>Understanding (NLU)</b>
                            <small>
                              Act:{" "}
                              <code>
                                {proof.result.pipeline.nlu.dialogue_act}
                              </code>{" "}
                              (
                              {Math.round(
                                (proof.result.pipeline.nlu.act_confidence ||
                                  0) * 100,
                              )}
                              %)
                            </small>
                            <small>
                              Route:{" "}
                              <code>{proof.result.pipeline.nlu.route}</code>
                              {proof.result.pipeline.nlu.goal
                                ? ` → ${proof.result.pipeline.nlu.goal}`
                                : ""}
                            </small>
                            {proof.result.pipeline.nlu.new_slots &&
                              Object.keys(proof.result.pipeline.nlu.new_slots)
                                .length > 0 && (
                                <small>
                                  Slots:{" "}
                                  <code>
                                    {JSON.stringify(
                                      proof.result.pipeline.nlu.new_slots,
                                    )}
                                  </code>
                                </small>
                              )}
                          </div>
                        )}
                        {proof.result.pipeline.retrieval?.candidates && (
                          <div className="pipecard">
                            <b>Retrieved evidence</b>
                            {proof.result.pipeline.retrieval.candidates
                              .slice(0, 3)
                              .map((c: Row) => (
                                <small key={c.id}>
                                  {c.title} [{c.id}] · {c.score}
                                </small>
                              ))}
                          </div>
                        )}
                        {proof.result.pipeline.composition && (
                          <div className="pipecard">
                            <b>Answer composer</b>
                            <small>
                              Frame:{" "}
                              <code>
                                {proof.result.pipeline.composition.frame}
                              </code>{" "}
                              · Style:{" "}
                              <code>
                                {proof.result.pipeline.composition.style}
                              </code>
                            </small>
                            {(
                              proof.result.pipeline.composition.reasons || []
                            ).map((r: string, ri: number) => (
                              <small key={ri}>{r}</small>
                            ))}
                          </div>
                        )}
                        {proof.result.pipeline.thinking && (
                          <div className="pipecard">
                            <b>
                              Thinking ({proof.result.pipeline.thinking.model})
                            </b>
                            <small>
                              Mode:{" "}
                              <code>
                                {proof.result.pipeline.thinking.effort}
                              </code>{" "}
                              · Stages:{" "}
                              <code>
                                {proof.result.pipeline.thinking.stages?.length
                                  ? proof.result.pipeline.thinking.stages.join(
                                      " → ",
                                    )
                                  : proof.result.pipeline.thinking
                                      .skipped_reason || "deterministic"}
                              </code>
                            </small>
                            {proof.result.pipeline.thinking.slm_ms > 0 && (
                              <small>
                                CPU: {proof.result.pipeline.thinking.slm_ms} ms
                                {proof.result.pipeline.thinking.tokens_per_sec
                                  ? ` (${proof.result.pipeline.thinking.tokens_per_sec} tok/s)`
                                  : ""}
                                {proof.result.pipeline.thinking.cached
                                  ? " · cached"
                                  : ""}
                              </small>
                            )}
                            {proof.result.pipeline.thinking
                              .fidelity_verified !== undefined && (
                              <small>
                                Fidelity gate:{" "}
                                {proof.result.pipeline.thinking
                                  .fidelity_verified
                                  ? "Passed evidence checks"
                                  : "Fallback to LKM Composer"}
                              </small>
                            )}
                            {proof.result.pipeline.thinking.thinking_trace && (
                              <details style={{ marginTop: 4 }}>
                                <summary style={{ cursor: "pointer" }}>
                                  Reasoning trace
                                </summary>
                                <pre style={{ fontSize: 11, marginTop: 4 }}>
                                  {
                                    proof.result.pipeline.thinking
                                      .thinking_trace
                                  }
                                </pre>
                              </details>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                    {!!proof.result?.conditional_outcomes?.length && (
                      <div className="pipecard">
                        <b>What would change the decision?</b>
                        {proof.result.conditional_outcomes.map(
                          (option: Row) => (
                            <small
                              key={JSON.stringify([option.field, option.value])}
                            >
                              If {option.field.replaceAll("_", " ")} ={" "}
                              {JSON.stringify(option.value)},{" "}
                              {Object.entries(option.output)
                                .map(([k, v]) => k + " = " + String(v))
                                .join(", ")}
                              {" [" + option.citations.join(", ") + "]"}
                            </small>
                          ),
                        )}
                      </div>
                    )}
                    <p className="meta">Execution trace</p>
                    <pre>{JSON.stringify(proof.result || proof, null, 2)}</pre>
                  </>
                ) : (
                  <p className="muted">
                    Run a question to inspect its evidence and evaluated rules.
                  </p>
                )}
              </aside>
            )}
          </div>
        ) : page === "Model Builder" ? (
          <Builder
            {...{ space, user, project, mid, refresh, go }}
            step={builderStep}
            setStep={BS}
            setMid={MI}
            setProject={PR}
            setAlias={A}
            openPlayground={(aliasId) => {
              A(aliasId);
              newChat();
            }}
          />
        ) : (
          <Workbench
            key={
              page + (page === "Operations" ? "" : mid + project) + user.actor
            }
            {...{
              page,
              space,
              user,
              project,
              mid,
              refresh,
              go,
              toBuilder,
              onDeleted,
            }}
          />
        )}
      </div>
    </div>
  );
}
