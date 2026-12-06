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
  ChevronRight,
  LoaderCircle,
} from "lucide-react";
import { api, json, root, Row, Space } from "./client";
import Workbench from "./workbench";
import { retrieveEvidence } from "./sdk";
const nav = [
  ["Playground", MessageSquare],
  ["Knowledge", BookOpen],
  ["Model studio", Boxes],
  ["Evaluations", FlaskConical],
  ["Deployments", GitBranch],
  ["Operations", Activity],
] as const;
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
  trace?: string;
  proof?: Row;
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
  const [customPrompts, CP] = useState<string[]>([]);
  useEffect(() => {
    if (alias && user)
      json(root + "/models/" + alias + "/capabilities")
        .then((v) => CP(v.prompts || []))
        .catch(() => CP([]));
  }, [alias, user]);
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
        const r = await api(
          "/v1/chat/completions",
          "POST",
          {
            model: alias,
            messages: [
              ...prior.map((x) => ({ role: x.role, content: x.text })),
              { role: "user", content: text },
            ],
          },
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
        { role: "assistant", text: answer, trace, proof: pr },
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
        <div className="navlabel">Workspace</div>
        <nav>
          {nav.map(([name, Icon]) => (
            <button
              key={name}
              className={page === name ? "nav active" : "nav"}
              onClick={() => {
                P(name);
                M(false);
                E("");
              }}
            >
              <Icon size={17} />
              {name}
              {name === "Knowledge" && (
                <ChevronRight className="navend" size={13} />
              )}
            </button>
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
                          ? customPrompts
                              .slice(0, 3)
                              .map((text) => ({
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
                          key={c.title}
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
                          <p>{t.text}</p>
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
                    <button className="plain" onClick={() => P("Knowledge")}>
                      <BookOpen size={14} />
                      Knowledge
                    </button>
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
                  <strong>Inspector</strong>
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
        ) : (
          <Workbench
            key={page + mid + project + user.actor}
            {...{ page, space, user, project, mid, refresh }}
            setMid={MI}
            setProject={changeProject}
          />
        )}
      </div>
    </div>
  );
}
