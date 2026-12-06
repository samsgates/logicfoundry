"use client";
/**
 * Guided "Rules & review" and "Evaluations" screens.
 *
 * Both used to be raw JSON editors. They now walk the user through the
 * process step by step, show rules and test results in plain language, and
 * keep the JSON editors under "Advanced" for power users.
 */
import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Hammer,
  Play,
  Plus,
  Save,
  Trash2,
  XCircle,
} from "lucide-react";
import { json, root, waitJob, Row, Space } from "./client";
import { evaluateModel, EvaluationInput } from "./sdk";
import { Tip } from "./guide";

const pretty = (x: unknown) => JSON.stringify(x, null, 2);
export const human = (s: string) =>
  String(s || "")
    .replace(/^case\./, "")
    .replaceAll("_", " ");

type Run = (fn: () => Promise<any>, update?: boolean) => Promise<void>;

/* ------------------------------------------------------------------ */
/* Plain-language rendering of rule conditions and values              */
/* ------------------------------------------------------------------ */

const CMP: Record<string, string> = {
  eq: "=",
  ne: "≠",
  lt: "<",
  lte: "≤",
  gt: ">",
  gte: "≥",
};

export function show(v: unknown): string {
  if (v === true) return "yes";
  if (v === false) return "no";
  if (v === null || v === undefined) return "—";
  if (Array.isArray(v)) return v.map(show).join(", ");
  if (typeof v === "object") return kv(v as Row);
  return String(v);
}

export function kv(o: Row | null | undefined): string {
  if (!o || typeof o !== "object") return show(o);
  const e = Object.entries(o);
  return e.length
    ? e.map(([k, v]) => `${human(k)}: ${show(v)}`).join(" · ")
    : "—";
}

export function cond(n: Row | undefined, top = true): string {
  if (!n || typeof n !== "object") return show(n);
  const a: Row[] = n.args || [];
  const sub = (x: Row) => cond(x, false);
  switch (n.op) {
    case "ref":
      return human(n.path);
    case "literal":
      return show(n.value);
    case "and":
    case "or": {
      const s = a.map(sub).join(n.op === "and" ? " and " : " or ");
      return top ? s : `(${s})`;
    }
    case "not":
      return a[0]?.op === "ref" ? `${sub(a[0])} is no` : `not ${sub(a[0])}`;
    case "in":
      return `${sub(a[0])} is one of ${sub(a[1])}`;
    case "exists":
      return `${sub(a[0])} is known`;
    case "days":
      return `days from ${sub(a[0])} to ${sub(a[1])}`;
    case "add_days":
      return `${sub(a[0])} + ${sub(a[1])} days`;
    default:
      if (CMP[n.op]) return `${sub(a[0])} ${CMP[n.op]} ${sub(a[1])}`;
      return `${n.op}(${a.map(sub).join(", ")})`;
  }
}

/** A bare boolean reference reads better as "x is yes". */
const when = (n: Row) =>
  n?.op === "ref" ? `${human(n.path)} is yes` : cond(n);

const STATUS: Record<string, string> = {
  answered: "Answered",
  clarify: "Asks for more information",
  needs_evidence: "Needs more facts",
  conflict: "Rules conflict",
  unsupported: "Not a known goal",
  invalid_facts: "Invalid inputs",
  limit_reached: "Too complex",
};
export const statusLabel = (s: string) => STATUS[s] || s;

const DISPOSITIONS = [
  {
    id: "approved",
    label: "Use for answers",
    help: "Rules and answers may rely on this passage.",
  },
  {
    id: "illustrative",
    label: "Example only",
    help: "Shown as an illustration, never used to decide.",
  },
  {
    id: "reference",
    label: "Reference",
    help: "Background that can be cited but does not drive decisions.",
  },
  {
    id: "excluded",
    label: "Exclude",
    help: "Ignored by the model.",
  },
] as const;

function Steps({
  steps,
  at,
  go,
}: {
  steps: { label: string; done: boolean }[];
  at: number;
  go: (i: number) => void;
}) {
  return (
    <div className="stepper flow" role="tablist" aria-label="Process">
      {steps.map((s, i) => (
        <button
          key={s.label}
          role="tab"
          aria-selected={at === i}
          className={
            "stepbtn " + (at === i ? "active " : "") + (s.done ? "done" : "")
          }
          onClick={() => go(i)}
        >
          <span className="stepnum">
            {s.done && at !== i ? <Check size={13} /> : i + 1}
          </span>
          <span>{s.label}</span>
        </button>
      ))}
    </div>
  );
}

function Check1({ ok, children }: { ok: boolean; children: React.ReactNode }) {
  return (
    <li className={ok ? "ok" : "no"}>
      {ok ? <CheckCircle2 size={15} /> : <XCircle size={15} />}
      <span>{children}</span>
    </li>
  );
}

/* ------------------------------------------------------------------ */
/* Rules & review                                                      */
/* ------------------------------------------------------------------ */

export function RulesReview({
  mid,
  user,
  draft,
  busy,
  run,
  toBuilder,
}: {
  mid: string;
  user: Row;
  draft: Row;
  busy: boolean;
  run: Run;
  toBuilder: (step: number) => void;
}) {
  const d = draft.draft;
  const [step, setStep] = useState(0);
  const [blocks, setBlocks] = useState<Row[]>(d.blocks);
  const [raw, setRaw] = useState(pretty(d));
  const [why, setWhy] = useState("Reviewed the rules and source passages.");
  const [onlyOpen, setOnlyOpen] = useState(false);
  const [limit, setLimit] = useState(40);
  useEffect(() => {
    setBlocks(draft.draft.blocks);
    setRaw(pretty(draft.draft));
  }, [draft]);

  const goals = Object.entries(d.goals || {}) as [string, Row][];
  const rules: Row[] = d.rules || [];
  const issues: Row[] = d.issues || [];
  const byId = useMemo(
    () => Object.fromEntries(blocks.map((b) => [b.id, b])),
    [blocks],
  );
  const usedBy = useMemo(() => {
    const m: Record<string, string[]> = {};
    for (const r of rules)
      for (const e of r.evidence_ids || []) (m[e] ||= []).push(r.rule_id);
    return m;
  }, [rules]);
  const open = blocks.filter(
    (b) => !DISPOSITIONS.some((x) => x.id === b.disposition),
  );
  const dirty = blocks.some(
    (b, i) => b.disposition !== d.blocks[i]?.disposition,
  );
  const approval = draft.approval;
  const approved = Boolean(approval?.approved);
  const rejected = approval && !approval.approved;
  const simple = (draft.workflow_mode || "simple") === "simple";
  const isAuthorRole = ["author", "admin"].includes(user.role);
  const isReviewerRole = ["reviewer", "admin"].includes(user.role);
  const sameAsAuthor = draft.author && draft.author === user.actor;

  const saveDraft = (next: Row, msg: string) =>
    run(async () => {
      await json(
        root + "/models/" + mid + "/draft",
        "PATCH",
        { draft: next },
        { "If-Match": String(draft.rev) },
      );
      return msg;
    }, true);

  const review = (approve: boolean) =>
    run(async () => {
      await json(root + "/models/" + mid + "/reviews", "POST", {
        revision: draft.rev,
        approve,
        reason: why,
      });
      if (approve) setStep(3);
      return approve
        ? "Revision approved. Next: build it in Model Builder → Build & test."
        : "Revision rejected. The author can change the rules and save a new revision.";
    }, true);

  const setDisp = (id: string, v: string) =>
    setBlocks((bs) =>
      bs.map((b) => (b.id === id ? { ...b, disposition: v } : b)),
    );

  const state = approved
    ? { cls: "ok", text: `Approved by ${approval.actor}` }
    : rejected
      ? { cls: "bad", text: `Rejected by ${approval.actor}` }
      : { cls: "wait", text: "Waiting for review" };

  const steps = [
    { label: "Check the rules", done: step > 0 || approved },
    { label: "Classify passages", done: open.length === 0 && !dirty },
    { label: "Approve", done: approved },
    { label: "Build", done: false },
  ];

  const shown = (onlyOpen ? open : blocks).slice(0, limit);
  const total = onlyOpen ? open.length : blocks.length;

  return (
    <>
      <div className="panel pad statusbar">
        <div className="row between">
          <div>
            <b>Revision {draft.rev}</b>{" "}
            <span className={"badge " + state.cls}>{state.text}</span>
            <p className="muted small">
              Last edited by {draft.author || "—"}. You are <b>{user.actor}</b>{" "}
              ({user.role}).{" "}
              {isReviewerRole && !sameAsAuthor
                ? "Your part: check the rules and passages, then approve or reject."
                : isAuthorRole
                  ? "Your part: check the rules, classify the passages and save. A different person with the reviewer role then approves."
                  : "You can read this revision. Authors edit it and reviewers approve it."}
            </p>
          </div>
          <div className="stats mini">
            <div>
              <small>Goals</small>
              <strong>{goals.length}</strong>
            </div>
            <div>
              <small>Rules</small>
              <strong>{rules.length}</strong>
            </div>
            <div>
              <small>Passages</small>
              <strong>{blocks.length}</strong>
            </div>
          </div>
        </div>
        {simple && (
          <p className="note">
            This model uses <b>Simple</b> mode: building it in Model Builder
            approves every passage automatically. Use this screen when you want
            to check or adjust the rules by hand.
          </p>
        )}
      </div>

      <Steps steps={steps} at={step} go={setStep} />

      {/* STEP 1: rules in plain language */}
      {step === 0 && (
        <div className="panel pad">
          <h2>
            1. Check the rules{" "}
            <Tip text="A goal is a question the model can decide or answer. Each rule says: when these inputs hold, give this answer, citing the source passages that justify it." />
          </h2>
          <p className="muted">
            Read each goal and its rules. If something is wrong, fix the source
            on the Knowledge screen and recompile, or edit the rules under
            Advanced.
          </p>
          {issues.length > 0 && (
            <div className="warnbox">
              <b>Open issues ({issues.length}) block approval</b>
              {issues.map((x, i) => (
                <small key={i}>{x.message || pretty(x)}</small>
              ))}
            </div>
          )}
          {!goals.length && (
            <p className="muted">
              No goals yet. Add knowledge and compile it in Model Builder.
            </p>
          )}
          {goals.map(([g, spec]) => {
            const rs = rules.filter((r) => r.goal === g);
            return (
              <div className="goalcard" key={g}>
                <div className="row between">
                  <b>{human(g)}</b>
                  <span className="pill">
                    {spec.kind === "reference" ? "Answer lookup" : "Decision"}
                  </span>
                </div>
                {spec.utterances?.length > 0 && (
                  <small className="muted">
                    Asked as: “{spec.utterances.slice(0, 2).join("”, “")}”
                  </small>
                )}
                {spec.kind === "reference" && spec.answer !== undefined && (
                  <div className="rule">
                    <span className="then">Answer: {show(spec.answer)}</span>
                    <Cites ids={spec.evidence || []} byId={byId} />
                  </div>
                )}
                {rs.map((r) => (
                  <div className="rule" key={r.rule_id}>
                    <span>
                      <em>If</em> {when(r.when)}
                    </span>
                    <span className="then">
                      <em>then</em> {kv(r.then)}
                    </span>
                    <Cites ids={r.evidence_ids || []} byId={byId} />
                  </div>
                ))}
                {!rs.length && spec.kind !== "reference" && (
                  <small className="muted">
                    No decision rules. The model answers this goal from the
                    retrieved passages.
                  </small>
                )}
              </div>
            );
          })}
          {Object.keys(d.fields || {}).length > 0 && (
            <>
              <h3>
                Inputs the rules use{" "}
                <Tip text="Facts a user or system supplies, for example a number of days or whether someone is staff." />
              </h3>
              <div className="chiprow">
                {Object.entries(d.fields as Row).map(([k, f]) => (
                  <span className="pill" key={k}>
                    {human(k)} · {f.type}
                  </span>
                ))}
              </div>
            </>
          )}
          <details className="advanced">
            <summary>Advanced: edit the model definition as JSON</summary>
            <label>
              Typed rules, source dispositions and examples
              <textarea
                className="code tall"
                spellCheck={false}
                value={raw}
                onChange={(e) => setRaw(e.target.value)}
              />
            </label>
            <button
              className="primary"
              disabled={busy || !isAuthorRole}
              title={isAuthorRole ? "" : "Only authors can edit the rules"}
              onClick={() => saveDraft(JSON.parse(raw), "Draft saved.")}
            >
              Save draft
            </button>
          </details>
          <div className="actions">
            <button className="primary" onClick={() => setStep(1)}>
              Next: classify passages
              <ArrowRight size={15} />
            </button>
          </div>
        </div>
      )}

      {/* STEP 2: classify passages */}
      {step === 1 && (
        <div className="panel pad">
          <h2>
            2. Classify the source passages{" "}
            <Tip text="Every passage needs a decision before approval, so reviewers sign off on exactly what the model may rely on." />
          </h2>
          <div className="legend">
            {DISPOSITIONS.map((x) => (
              <span key={x.id}>
                <b>{x.label}</b> {x.help}
              </span>
            ))}
          </div>
          <div className="progress">
            <div
              style={{
                width:
                  (blocks.length
                    ? ((blocks.length - open.length) / blocks.length) * 100
                    : 100) + "%",
              }}
            />
          </div>
          <div className="row between">
            <small className="muted">
              {blocks.length - open.length} of {blocks.length} classified
              {dirty ? " · unsaved changes" : ""}
            </small>
            <div className="actions tight">
              <label className="checkrow inline">
                <input
                  type="checkbox"
                  checked={onlyOpen}
                  onChange={(e) => setOnlyOpen(e.target.checked)}
                />
                <span>Only unclassified</span>
              </label>
              <button
                className="outline"
                disabled={!open.length}
                onClick={() =>
                  setBlocks((bs) =>
                    bs.map((b) =>
                      DISPOSITIONS.some((x) => x.id === b.disposition)
                        ? b
                        : { ...b, disposition: "approved" },
                    ),
                  )
                }
              >
                Use all unclassified for answers
              </button>
            </div>
          </div>
          {shown.map((b) => (
            <div
              className={
                "clause passage " +
                (DISPOSITIONS.some((x) => x.id === b.disposition) ? "" : "open")
              }
              key={b.id}
            >
              <small>
                {b.id}
                {b.title ? ` · ${b.title}` : ""}
                {usedBy[b.id]?.length
                  ? ` · used by ${usedBy[b.id].length} rule${usedBy[b.id].length === 1 ? "" : "s"}: ${usedBy[b.id].join(", ")}`
                  : " · not used by any rule"}
              </small>
              <p>{b.text}</p>
              <div
                className="segmented"
                role="radiogroup"
                aria-label={"Disposition " + b.id}
              >
                {DISPOSITIONS.map((x) => (
                  <button
                    key={x.id}
                    role="radio"
                    aria-checked={b.disposition === x.id}
                    className={b.disposition === x.id ? "on" : ""}
                    title={x.help}
                    onClick={() => setDisp(b.id, x.id)}
                  >
                    {x.label}
                  </button>
                ))}
              </div>
            </div>
          ))}
          {total > limit && (
            <button className="textlink" onClick={() => setLimit(limit + 40)}>
              Show more ({total - limit} left)
            </button>
          )}
          <div className="actions">
            <button
              className="primary"
              disabled={busy || !dirty || !isAuthorRole}
              title={
                isAuthorRole ? "" : "Only authors can save classifications"
              }
              onClick={() =>
                saveDraft({ ...d, blocks }, "Classifications saved.")
              }
            >
              <Save size={14} />
              Save classifications
            </button>
            <button className="outline" onClick={() => setStep(2)}>
              Next: approve
              <ArrowRight size={15} />
            </button>
          </div>
          {!isAuthorRole && dirty && (
            <p className="muted small">
              Only authors can save classifications. Switch identity in the
              profile menu, or ask the author.
            </p>
          )}
        </div>
      )}

      {/* STEP 3: approve */}
      {step === 2 && (
        <div className="panel pad">
          <h2>
            3. Approve revision {draft.rev}{" "}
            <Tip text="Approval applies to this exact revision. Any later edit creates a new revision that needs a new approval." />
          </h2>
          <ul className="checklist">
            <Check1 ok={!dirty}>
              All changes are saved
              {dirty ? " (save your classifications first)" : ""}
            </Check1>
            <Check1 ok={open.length === 0}>
              Every passage is classified
              {open.length ? ` (${open.length} left)` : ""}
            </Check1>
            <Check1 ok={issues.length === 0}>
              No open issues{issues.length ? ` (${issues.length})` : ""}
            </Check1>
            <Check1 ok={goals.length > 0}>
              The model has at least one goal
            </Check1>
            <Check1 ok={isReviewerRole && !sameAsAuthor}>
              You are a reviewer and not the person who made this revision
              {!isReviewerRole
                ? " (switch to a reviewer identity in the profile menu)"
                : sameAsAuthor
                  ? " (a different person must approve)"
                  : ""}
            </Check1>
          </ul>
          <label>
            Review note
            <input value={why} onChange={(e) => setWhy(e.target.value)} />
          </label>
          <div className="actions">
            <button
              className="outline"
              disabled={busy || !isReviewerRole}
              onClick={() => review(false)}
            >
              Reject
            </button>
            <button
              className="primary"
              disabled={
                busy ||
                dirty ||
                open.length > 0 ||
                issues.length > 0 ||
                !isReviewerRole ||
                Boolean(sameAsAuthor)
              }
              onClick={() => review(true)}
            >
              Approve revision
            </button>
          </div>
        </div>
      )}

      {/* STEP 4: build */}
      {step === 3 && (
        <div className="panel pad">
          <h2>4. Build the approved revision</h2>
          {approved ? (
            <p className="muted">
              Revision {draft.rev} is approved by {approval.actor}. Build it to
              get a signed, testable model with a quality score.
            </p>
          ) : (
            <p className="muted">
              {simple
                ? "Simple-mode models are approved automatically when you build."
                : "This revision is not approved yet. Finish step 3 first."}
            </p>
          )}
          <div className="actions">
            <button
              className="primary"
              disabled={!approved && !simple}
              onClick={() => toBuilder(4)}
            >
              <Hammer size={15} />
              Go to Build & test
            </button>
          </div>
        </div>
      )}
    </>
  );
}

function Cites({ ids, byId }: { ids: string[]; byId: Record<string, Row> }) {
  if (!ids.length) return null;
  return (
    <span className="cites">
      {ids.map((id) => (
        <span
          key={id}
          className="cite"
          title={byId[id]?.text || "Passage not in this draft"}
        >
          {id}
        </span>
      ))}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Evaluations                                                         */
/* ------------------------------------------------------------------ */

type Case = Row;

function FactInputs({
  fields,
  facts,
  set,
}: {
  fields: Row;
  facts: Row;
  set: (f: Row) => void;
}) {
  const entries = Object.entries(fields || {});
  if (!entries.length)
    return <p className="muted small">This model has no typed inputs.</p>;
  const put = (k: string, v: unknown) => {
    const next = { ...facts };
    if (v === "" || v === undefined) delete next[k];
    else next[k] = v;
    set(next);
  };
  return (
    <div className="formgrid">
      {entries.map(([k, f]: [string, Row]) => (
        <label key={k}>
          {human(k)}
          {f.type === "boolean" ? (
            <select
              value={k in facts ? String(facts[k]) : ""}
              onChange={(e) =>
                put(k, e.target.value === "" ? "" : e.target.value === "true")
              }
            >
              <option value="">Not given</option>
              <option value="true">Yes</option>
              <option value="false">No</option>
            </select>
          ) : f.type === "integer" || f.type === "number" ? (
            <input
              type="number"
              placeholder="Not given"
              value={k in facts ? String(facts[k]) : ""}
              onChange={(e) =>
                put(k, e.target.value === "" ? "" : Number(e.target.value))
              }
            />
          ) : f.enum || f.values ? (
            <select
              value={k in facts ? String(facts[k]) : ""}
              onChange={(e) => put(k, e.target.value)}
            >
              <option value="">Not given</option>
              {(f.enum || f.values).map((v: string) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          ) : (
            <input
              type={f.type === "date" ? "date" : "text"}
              placeholder="Not given"
              value={k in facts ? String(facts[k]) : ""}
              onChange={(e) => put(k, e.target.value)}
            />
          )}
        </label>
      ))}
    </div>
  );
}

export function Evaluations({
  mid,
  space,
  user,
  draft,
  busy,
  run,
}: {
  mid: string;
  space: Space;
  user: Row;
  draft: Row;
  busy: boolean;
  run: Run;
}) {
  const d = draft.draft;
  const builds = space.builds.filter((b) => b.model === mid);
  const deploys = space.deployments.filter((v) => v.model === mid);
  const goalIds = Object.keys(d.goals || {});
  const [step, setStep] = useState(0);
  const [bid, setBid] = useState(builds[0]?.id || "");
  const [cases, setCases] = useState<Case[]>(d.examples || []);
  const [raw, setRaw] = useState(pretty(d.examples || []));
  const [results, setResults] = useState<Row | null>(null);
  const [changed, setChanged] = useState<Row[] | null>(null);
  const [editing, setEditing] = useState<number | null>(null);
  const [form, setForm] = useState<Case>({
    goal: goalIds[0] || "",
    facts: {},
    status: "answered",
    output: {},
  });
  const [outRaw, setOutRaw] = useState("{}");
  const [caseLimit, setCaseLimit] = useState(15);
  // Try one case
  const [dep, setDep] = useState(deploys[0]?.id || "");
  const [tGoal, setTGoal] = useState(goalIds[0] || "");
  const [tFacts, setTFacts] = useState<Row>({});
  const [mode, setMode] = useState("inspect");
  const [tried, setTried] = useState<Row | null>(null);

  useEffect(() => {
    setCases(draft.draft.examples || []);
    setRaw(pretty(draft.draft.examples || []));
  }, [draft]);
  useEffect(() => {
    if (!builds.some((b) => b.id === bid)) setBid(builds[0]?.id || "");
  }, [space]);

  const saved = pretty(cases) === pretty(d.examples || []);
  const build = builds.find((b) => b.id === bid);
  const liveIn = (b: Row) =>
    deploys.filter((x) => x.digest === b.digest).map((x) => x.environment);
  const update = (next: Case[]) => {
    setCases(next);
    setRaw(pretty(next));
    setResults(null);
  };

  function startEdit(i: number | null) {
    setEditing(i);
    const c =
      i === null
        ? { goal: goalIds[0] || "", facts: {}, status: "answered", output: {} }
        : cases[i];
    setForm({ ...c, facts: { ...(c.facts || {}) } });
    setOutRaw(pretty(c.output ?? null));
  }
  function commitEdit() {
    let output: unknown;
    try {
      output = JSON.parse(outRaw || "null");
    } catch {
      run(async () => {
        throw Error(
          'Expected answer must be valid JSON, for example {"eligible": true}',
        );
      });
      return;
    }
    const c: Case = { goal: form.goal, facts: form.facts, status: form.status };
    if (form.status === "answered" || output !== null) c.output = output;
    const next = [...cases];
    if (editing === null || editing < 0) next.push(c);
    else next[editing] = c;
    update(next);
    setEditing(null);
  }

  const runSuite = () =>
    run(async () => {
      const cs = await json(root + "/evaluation-sets", "POST", {
        model: mid,
        cases: JSON.parse(raw),
      });
      const j = await json(root + "/evaluations", "POST", {
        build: bid,
        set: cs.id,
      });
      await waitJob(j.id);
      setResults((await json(root + "/evaluations/" + j.id)).result);
      setStep(2);
    });

  const steps = [
    { label: "Choose a build", done: Boolean(bid) && step > 0 },
    { label: "Prepare test cases", done: cases.length > 0 && step > 1 },
    { label: "Run and read results", done: Boolean(results) },
  ];

  return (
    <>
      <div className="panel pad statusbar">
        <p className="muted small">
          A <b>build</b> is a frozen, signed copy of your model. A{" "}
          <b>test case</b> gives the inputs and the answer you expect. A build
          is <b>qualified</b> when every test case passes, and only qualified
          builds can be deployed.
        </p>
      </div>

      <Steps steps={steps} at={step} go={setStep} />

      {step === 0 && (
        <div className="panel pad">
          <h2>1. Choose the build to test</h2>
          {!builds.length && (
            <p className="muted">
              No builds yet. Build the model in Model Builder → Build & test.
            </p>
          )}
          <div className="choicelist">
            {builds.map((b, i) => (
              <label
                key={b.id}
                className={"choice " + (b.id === bid ? "on" : "")}
              >
                <input
                  type="radio"
                  name="build"
                  checked={b.id === bid}
                  onChange={() => setBid(b.id)}
                />
                <span>
                  <b>
                    {b.digest.slice(0, 12)}
                    {i === 0 ? " · newest" : ""}
                  </b>
                  <small>
                    {b.created_at
                      ? new Date(b.created_at * 1000).toLocaleString()
                      : ""}
                    {liveIn(b).length
                      ? ` · live in ${liveIn(b).join(", ")}`
                      : ""}
                  </small>
                </span>
                <span
                  className={
                    "badge " + (b.status === "qualified" ? "ok" : "wait")
                  }
                >
                  {b.status}
                </span>
              </label>
            ))}
          </div>
          <div className="actions">
            <button
              className="primary"
              disabled={!bid}
              onClick={() => setStep(1)}
            >
              Next: test cases
              <ArrowRight size={15} />
            </button>
            <button
              className="outline"
              disabled={!bid || busy}
              title="Compare the current draft with this build and list every case whose answer changes"
              onClick={() =>
                run(async () => {
                  const r = await json(
                    root + "/models/" + mid + "/compare?baseline=" + bid,
                  );
                  setChanged(r.witnesses || []);
                })
              }
            >
              What changed since this build?
            </button>
          </div>
          {changed && (
            <div className="subpanel">
              <h3>
                {changed.length
                  ? `${changed.length} case${changed.length === 1 ? "" : "s"} answer differently in the current draft`
                  : "No differences: the current draft answers like this build."}
              </h3>
              {changed.length > 0 && (
                <table className="grid">
                  <thead>
                    <tr>
                      <th>Goal</th>
                      <th>Inputs</th>
                      <th>This build</th>
                      <th>Current draft</th>
                    </tr>
                  </thead>
                  <tbody>
                    {changed.slice(0, 50).map((w, i) => (
                      <tr key={i}>
                        <td className="nowrap">{human(w.goal)}</td>
                        <td>{kv(w.facts)}</td>
                        <td>
                          {statusLabel(w.before.status)}
                          {w.before.output ? ` · ${kv(w.before.output)}` : ""}
                        </td>
                        <td>
                          {statusLabel(w.after.status)}
                          {w.after.output ? ` · ${kv(w.after.output)}` : ""}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}
        </div>
      )}

      {step === 1 && (
        <div className="panel pad">
          <div className="row between">
            <h2>
              2. Prepare test cases{" "}
              <Tip text="Cases start from the model's saved examples, including answers you marked thumbs-up in the Playground." />
            </h2>
            <span className="muted small">
              {cases.length} case{cases.length === 1 ? "" : "s"}
              {saved ? "" : " · not saved to the model"}
            </span>
          </div>
          <table className="grid">
            <thead>
              <tr>
                <th>Goal</th>
                <th>Inputs</th>
                <th>Expected answer</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {cases.slice(0, caseLimit).map((c, i) => (
                <tr key={i}>
                  <td className="nowrap">{human(c.goal)}</td>
                  <td>{kv(c.facts)}</td>
                  <td>
                    {statusLabel(c.status)}
                    {c.output ? ` · ${kv(c.output)}` : ""}
                  </td>
                  <td className="rowtools">
                    <button className="textlink" onClick={() => startEdit(i)}>
                      Edit
                    </button>
                    <button
                      className="icon"
                      aria-label={"Remove case " + (i + 1)}
                      onClick={() => update(cases.filter((_, j) => j !== i))}
                    >
                      <Trash2 size={14} />
                    </button>
                  </td>
                </tr>
              ))}
              {!cases.length && (
                <tr>
                  <td colSpan={4} className="muted">
                    No test cases yet. Add one below, or rate good answers
                    thumbs-up in the Playground.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
          {cases.length > caseLimit && (
            <button
              className="textlink"
              onClick={() => setCaseLimit(cases.length)}
            >
              Show all {cases.length} cases
            </button>
          )}
          {editing === null ? (
            <button className="outline" onClick={() => startEdit(-1)}>
              <Plus size={14} />
              Add a test case
            </button>
          ) : (
            <div className="subpanel">
              <h3>
                {editing >= 0 ? `Edit case ${editing + 1}` : "New test case"}
              </h3>
              <div className="formgrid">
                <label>
                  Goal
                  <select
                    value={form.goal}
                    onChange={(e) => setForm({ ...form, goal: e.target.value })}
                  >
                    {goalIds.map((g) => (
                      <option key={g} value={g}>
                        {human(g)}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Expected result
                  <select
                    value={form.status}
                    onChange={(e) =>
                      setForm({ ...form, status: e.target.value })
                    }
                  >
                    {Object.entries(STATUS).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <b className="small">Inputs</b>
              <FactInputs
                fields={d.fields}
                facts={form.facts}
                set={(f) => setForm({ ...form, facts: f })}
              />
              <label>
                Expected answer (JSON)
                <input
                  className="mono"
                  value={outRaw}
                  placeholder='{"eligible": true}'
                  onChange={(e) => setOutRaw(e.target.value)}
                />
              </label>
              <div className="actions">
                <button className="primary" onClick={commitEdit}>
                  {editing >= 0 ? "Update case" : "Add case"}
                </button>
                <button className="outline" onClick={() => setEditing(null)}>
                  Cancel
                </button>
              </div>
            </div>
          )}
          <details className="advanced">
            <summary>Advanced: edit all cases as JSON</summary>
            <label>
              Expected outcomes
              <textarea
                className="code tall"
                value={raw}
                onChange={(e) => {
                  setRaw(e.target.value);
                  try {
                    setCases(JSON.parse(e.target.value));
                  } catch {
                    /* keep typing */
                  }
                }}
              />
            </label>
          </details>
          <div className="actions">
            <button
              className="primary"
              disabled={busy || !bid || !cases.length}
              onClick={runSuite}
            >
              <Play size={14} />
              Run evaluation
            </button>
            <button
              className="outline"
              disabled={
                busy ||
                saved ||
                (user.role !== "author" && user.role !== "admin")
              }
              title="Store these cases with the model. This creates a new revision, which needs approval again in Governed mode."
              onClick={() =>
                run(async () => {
                  await json(
                    root + "/models/" + mid + "/draft",
                    "PATCH",
                    { draft: { ...d, examples: cases } },
                    { "If-Match": String(draft.rev) },
                  );
                  return "Test cases saved to the model.";
                }, true)
              }
            >
              <Save size={14} />
              Save cases to the model
            </button>
          </div>
          {!saved && (
            <p className="muted small">
              Unsaved cases are still used when you run the evaluation. Save
              them to keep them for future builds.
            </p>
          )}
        </div>
      )}

      {step === 2 && (
        <div className="panel pad">
          <h2>3. Results</h2>
          {!results ? (
            <>
              <p className="muted">
                Run the evaluation to see which cases pass on build{" "}
                {build?.digest.slice(0, 12) || "—"}.
              </p>
              <button
                className="primary"
                disabled={busy || !bid || !cases.length}
                onClick={runSuite}
              >
                <Play size={14} />
                Run evaluation
              </button>
            </>
          ) : (
            <>
              <div className={"verdict " + (results.qualified ? "ok" : "bad")}>
                {results.qualified ? (
                  <CheckCircle2 size={20} />
                ) : (
                  <XCircle size={20} />
                )}
                <div>
                  <b>{results.qualified ? "Qualified" : "Not qualified"}</b>
                  <small>
                    {results.passed} of {results.total} cases pass on build{" "}
                    {build?.digest.slice(0, 12)}.{" "}
                    {results.qualified
                      ? "This build can be deployed."
                      : "Fix the rules or the expected answers, rebuild, and run again."}
                  </small>
                </div>
              </div>
              <table className="grid">
                <thead>
                  <tr>
                    <th />
                    <th>Goal</th>
                    <th>Inputs</th>
                    <th>Expected</th>
                    <th>Model answered</th>
                  </tr>
                </thead>
                <tbody>
                  {(results.cases || []).map((r: Row) => (
                    <tr key={r.case} className={r.passed ? "" : "failrow"}>
                      <td>
                        {r.passed ? (
                          <CheckCircle2 size={15} className="okicon" />
                        ) : (
                          <XCircle size={15} className="badicon" />
                        )}
                      </td>
                      <td className="nowrap">{human(r.goal)}</td>
                      <td>{kv(cases[r.case]?.facts)}</td>
                      <td>
                        {statusLabel(r.expected.status)}
                        {r.expected.output ? ` · ${kv(r.expected.output)}` : ""}
                      </td>
                      <td>
                        {statusLabel(r.actual.status)}
                        {r.actual.output ? ` · ${kv(r.actual.output)}` : ""}
                        {r.actual.missing?.length
                          ? ` · needs ${r.actual.missing.map(human).join(", ")}`
                          : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <details className="advanced">
                <summary>Raw result</summary>
                <pre>{pretty(results)}</pre>
              </details>
            </>
          )}
        </div>
      )}

      <div className="panel pad">
        <h2>
          Try one case{" "}
          <Tip text="Ask a deployed model for one decision with your own inputs. Use it to explore before writing test cases." />
        </h2>
        {!deploys.length ? (
          <p className="muted">Deploy or build the model to try cases.</p>
        ) : (
          <>
            <div className="formgrid">
              <label>
                Deployment
                <select value={dep} onChange={(e) => setDep(e.target.value)}>
                  {deploys.map((x) => (
                    <option key={x.id}>{x.id}</option>
                  ))}
                </select>
              </label>
              <label>
                Goal
                <select
                  value={tGoal}
                  onChange={(e) => setTGoal(e.target.value)}
                >
                  {goalIds.map((g) => (
                    <option key={g} value={g}>
                      {human(g)}
                    </option>
                  ))}
                </select>
              </label>
              <label title="Inspect only reads. Simulate shows what connectors would do. Live calls connectors for real.">
                Mode
                <select value={mode} onChange={(e) => setMode(e.target.value)}>
                  <option value="inspect">Inspect (read only)</option>
                  <option value="simulate">Simulate connectors</option>
                  <option value="live">Live</option>
                </select>
              </label>
            </div>
            <b className="small">Inputs</b>
            <FactInputs fields={d.fields} facts={tFacts} set={setTFacts} />
            <div className="actions">
              <button
                className="primary"
                disabled={busy || !dep || !tGoal}
                onClick={() =>
                  run(async () => {
                    setTried(
                      await evaluateModel({
                        model: dep,
                        goal: tGoal,
                        mode: mode as EvaluationInput["mode"],
                        facts: tFacts,
                      }),
                    );
                  })
                }
              >
                <Play size={14} />
                Evaluate
              </button>
            </div>
            {tried && (
              <div className="subpanel">
                <div className="row between">
                  <b>
                    {statusLabel(tried.status)}
                    {tried.output ? `: ${kv(tried.output)}` : ""}
                  </b>
                  <button
                    className="outline"
                    onClick={() => {
                      update([
                        ...cases,
                        {
                          goal: tGoal,
                          facts: tFacts,
                          status: tried.status,
                          ...(tried.output !== undefined
                            ? { output: tried.output }
                            : {}),
                        },
                      ]);
                      setStep(1);
                    }}
                  >
                    <Plus size={14} />
                    Add as test case
                  </button>
                </div>
                {tried.missing?.length > 0 && (
                  <small className="muted">
                    To decide, the model needs:{" "}
                    {tried.missing.map(human).join(", ")}
                  </small>
                )}
                {tried.citations?.length > 0 && (
                  <small className="muted">
                    Based on passages: {tried.citations.join(", ")}
                  </small>
                )}
                <details className="advanced">
                  <summary>Raw result</summary>
                  <pre>{pretty(tried)}</pre>
                </details>
              </div>
            )}
          </>
        )}
      </div>
    </>
  );
}
