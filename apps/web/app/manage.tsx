"use client";
import { useState } from "react";
import { AlertTriangle, Boxes, FolderOpen, Trash2, X } from "lucide-react";
import { json, root, Row, Space } from "./client";
import { Tip } from "./guide";

type Target = { kind: "model" | "project"; id: string; name: string };

/** Operations › Projects & models: overview plus safe deletion. */
export default function ManageProjects({
  space,
  user,
  busy,
  run,
  onDeleted,
}: {
  space: Space;
  user: Row;
  busy: boolean;
  run: (fn: () => Promise<any>, update?: boolean) => Promise<void>;
  onDeleted: (kind: "model" | "project", id: string) => Promise<void>;
}) {
  const [target, setTarget] = useState<Target | null>(null);
  const [impact, setImpact] = useState<Row | null>(null);
  const [typed, setTyped] = useState("");
  const canDeleteModel = ["author", "operator", "admin"].includes(user.role);

  function open(t: Target) {
    setTarget(t);
    setImpact(null);
    setTyped("");
    run(async () => {
      setImpact(
        await json(
          root +
            (t.kind === "model" ? "/models/" : "/projects/") +
            t.id +
            "/dependencies",
        ),
      );
    });
  }

  function confirm() {
    if (!target) return;
    const t = target;
    run(async () => {
      const r = await json(
        root +
          (t.kind === "model" ? "/models/" : "/projects/") +
          t.id +
          "?confirm=" +
          encodeURIComponent(t.id),
        "DELETE",
      );
      setTarget(null);
      setImpact(null);
      await onDeleted(t.kind, t.id);
      return t.kind === "model"
        ? `Deleted model ${t.name} and everything that depended on it.`
        : `Deleted project ${t.name} and its ${r.models.length} model${r.models.length === 1 ? "" : "s"}.`;
    });
  }

  const deps = (rows: Row[] = []) =>
    rows.filter((d) => d.count > 0).map((d) => `${d.count} ${d.label}`);

  return (
    <>
      <p className="muted">
        Every model belongs to a project. Deleting a model removes its sources,
        builds, deployments, evaluations and feedback. Deleting a project
        deletes all of its models first. The audit log keeps a record of each
        deletion.
      </p>
      {target && (
        <div
          className="dangerbox"
          role="dialog"
          aria-label={"Delete " + target.kind}
        >
          <div className="row between">
            <h2>
              <AlertTriangle size={17} /> Delete {target.kind} “{target.name}”?
            </h2>
            <button
              className="icon"
              aria-label="Cancel deletion"
              onClick={() => setTarget(null)}
            >
              <X size={16} />
            </button>
          </div>
          {!impact ? (
            <p className="muted">Checking what depends on it…</p>
          ) : (
            <>
              <p>This cannot be undone. It permanently removes:</p>
              <ul className="impact">
                {target.kind === "project" &&
                  impact.models.map((m: Row) => (
                    <li key={m.model.id}>
                      Model <b>{m.model.name}</b>
                      {deps(m.dependencies).length
                        ? ` with ${deps(m.dependencies).join(", ")}`
                        : ""}
                    </li>
                  ))}
                {deps(impact.dependencies).map((d) => (
                  <li key={d}>{d}</li>
                ))}
                {target.kind === "model" &&
                  !deps(impact.dependencies).length && (
                    <li>
                      The model and its draft (nothing else depends on it)
                    </li>
                  )}
              </ul>
              {(() => {
                const live: Row[] =
                  target.kind === "model"
                    ? impact.deployments
                    : impact.models.flatMap((m: Row) => m.deployments);
                return live.length ? (
                  <div className="warnbox">
                    <b>
                      <AlertTriangle size={14} /> {live.length} live deployment
                      {live.length === 1 ? "" : "s"} will stop answering
                    </b>
                    <small>{live.map((d) => d.id).join(", ")}</small>
                  </div>
                ) : null;
              })()}
              {impact.running_jobs.length > 0 && (
                <div className="alert">
                  {impact.running_jobs.length} background job
                  {impact.running_jobs.length === 1 ? " is" : "s are"} still
                  running. Wait for{" "}
                  {impact.running_jobs.length === 1 ? "it" : "them"} to finish
                  (Operations › Health), then try again.
                </div>
              )}
              <label>
                Type <code>{target.id}</code> to confirm{" "}
                <Tip text="Typing the id protects against deleting the wrong item." />
                <input
                  value={typed}
                  aria-label="Confirm id"
                  onChange={(e) => setTyped(e.target.value)}
                />
              </label>
              <div className="actions">
                <button
                  className="primary danger"
                  disabled={
                    busy ||
                    typed !== target.id ||
                    impact.running_jobs.length > 0
                  }
                  onClick={confirm}
                >
                  <Trash2 size={14} />
                  Delete {target.kind} permanently
                </button>
                <button className="outline" onClick={() => setTarget(null)}>
                  Cancel
                </button>
              </div>
            </>
          )}
        </div>
      )}
      {space.projects.map((p) => {
        const models = space.models.filter((m) => m.project === p.id);
        const mine = user.role === "admin" || p.owner === user.actor;
        return (
          <div className="panel pad" key={p.id}>
            <div className="row between">
              <h2>
                <FolderOpen size={17} /> {p.name}{" "}
                <small className="muted">({p.id})</small>
              </h2>
              <button
                className="outline danger"
                disabled={busy || !mine}
                title={
                  mine
                    ? "Delete this project and all of its models"
                    : "Only the project owner or an administrator can delete a project"
                }
                onClick={() =>
                  open({ kind: "project", id: p.id, name: p.name })
                }
              >
                <Trash2 size={14} />
                Delete project
              </button>
            </div>
            {models.map((m) => {
              const builds = space.builds.filter((b) => b.model === m.id);
              const live = space.deployments.filter((d) => d.model === m.id);
              return (
                <div className="listrow static" key={m.id}>
                  <Boxes size={16} />
                  <span>
                    <b>{m.name}</b>
                    <small>
                      {m.id} · {builds.length} build
                      {builds.length === 1 ? "" : "s"}
                      {live.length
                        ? ` · live in ${live.map((d) => d.environment).join(", ")}`
                        : " · not deployed"}
                    </small>
                  </span>
                  <button
                    className="outline danger"
                    disabled={busy || !canDeleteModel}
                    aria-label={"Delete model " + m.name}
                    onClick={() =>
                      open({ kind: "model", id: m.id, name: m.name })
                    }
                  >
                    <Trash2 size={14} />
                    Delete
                  </button>
                </div>
              );
            })}
            {!models.length && (
              <p className="muted small">No models in this project.</p>
            )}
          </div>
        );
      })}
    </>
  );
}
