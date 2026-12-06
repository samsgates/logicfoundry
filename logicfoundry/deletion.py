"""Delete a model or a whole project together with everything that depends on it.

A model owns its knowledge sources, draft, reviews, builds (and their signed
artifacts), deployments (aliases) and their history, evaluation sets and runs,
feedback, proofs, conversations and invocations. A project owns its models plus
project-scoped records such as cases, connectors and receipts.

The audit log is kept on purpose: it is the record that the deletion happened.
Build digests are added to the revocation list so an exported copy of a deleted
model can no longer be promoted or served by this workspace.
"""

import os

from fastapi import APIRouter, Request
from sqlalchemy import or_, and_, distinct

from .storage import *
from .access import principal, permit, object_for

r = APIRouter(prefix="/lkm/v1")

# Records that never belong to a single model or project.
KEEP = {
    "audit",
    "revoked",
    "tenants",
    "keys",
    "grants",
    "members",
    "oidc",
    "rate",
    "projects",
    "models",
    "production_signoff",
}
ACTIVE = ("accepted", "running")
LABELS = {
    "sources": ("knowledge source", "knowledge sources"),
    "builds": ("build", "builds"),
    "aliases": ("deployment", "deployments"),
    "history": ("deployment history entry", "deployment history entries"),
    "jobs": ("background job", "background jobs"),
    "sets": ("evaluation set", "evaluation sets"),
    "reviews": ("review", "reviews"),
    "feedback": ("feedback entry", "feedback entries"),
    "proofs": ("answer proof", "answer proofs"),
    "conversations": ("conversation", "conversations"),
    "invocations": ("API invocation", "API invocations"),
    "cases": ("case", "cases"),
    "tools": ("connector", "connectors"),
    "receipts": ("connector receipt", "connector receipts"),
    "writes": ("live-write switch", "live-write switches"),
}


def _kinds(t):
    with tx(t) as c:
        return [
            k
            for (k,) in c.execute(
                select(distinct(records.c.kind)).where(records.c.tenant == t)
            )
            if k not in KEEP
        ]


def _model_filter(mid):
    body = records.c.body
    return or_(
        body["model"].as_string() == mid,
        body["inputs"]["model"].as_string() == mid,
        body["alias"].as_string().startswith(mid + ":"),
        and_(records.c.kind == "aliases", records.c.id.startswith(mid + ":")),
    )


def _project_filter(pid):
    body = records.c.body
    return or_(
        body["project"].as_string() == pid,
        body["inputs"]["project"].as_string() == pid,
    )


def _matching(t, cond):
    """{kind: [row, ...]} for every deletable record that matches ``cond``."""
    out = {}
    with tx(t) as c:
        for kind in _kinds(t):
            rows = [
                unpack(row)
                for row in c.execute(
                    select(records).where(clause(t, kind), cond)
                )
            ]
            if rows:
                out[kind] = rows
    return out


def _summary(found):
    return [
        {"kind": k, "label": LABELS.get(k, (k, k))[len(v) != 1], "count": len(v)}
        for k, v in sorted(found.items())
    ]


def _blocking_jobs(found):
    return [
        j["id"]
        for j in found.get("jobs", [])
        if j.get("status") in ACTIVE
    ]


def _model_impact(p, m):
    found = _matching(p["tenant"], _model_filter(m["id"]))
    deployments = [
        {"id": a["id"], "environment": a.get("environment")}
        for a in found.get("aliases", [])
    ]
    return found, {
        "model": {"id": m["id"], "name": m.get("name"), "project": m["project"]},
        "deployments": deployments,
        "dependencies": _summary(found),
        "running_jobs": _blocking_jobs(found),
    }


def _purge(t, found, extra_ids=()):
    """Delete the matched records, revoke build digests and drop orphaned blobs."""
    objects = set()
    with tx(t) as c:
        for kind, rows in found.items():
            for row in rows:
                for key in ("blob", "digest", "snapshot_blob"):
                    if isinstance(row.get(key), str):
                        objects.add(row[key])
                if kind == "builds" and row.get("digest"):
                    if not get(t, "revoked", row["digest"], True):
                        put(
                            t,
                            "revoked",
                            {
                                "project": row.get("project"),
                                "reason": "model deleted",
                            },
                            row["digest"],
                        )
                c.execute(delete(records).where(clause(t, kind, row["id"])))
        job_ids = {j["id"] for j in found.get("jobs", [])}
        if job_ids:
            for row in listing(t, "idem"):
                if row.get("job") in job_ids:
                    c.execute(delete(records).where(clause(t, "idem", row["id"])))
        for kind, rid in extra_ids:
            c.execute(delete(records).where(clause(t, kind, rid)))
    referenced = (
        {s.get("blob") for s in listing(t, "sources")}
        | {b.get("digest") for b in listing(t, "builds")}
        | {v.get("snapshot_blob") for v in listing(t, "reviews")}
    )
    for digest in objects - referenced - {None}:
        if len(digest) != 64:
            continue
        key = sha(t.encode()) + "/" + digest
        try:
            if os.getenv("LF_BUCKET"):
                import boto3

                boto3.client("s3", endpoint_url=os.getenv("LF_S3_URL")).delete_object(
                    Bucket=os.environ["LF_BUCKET"], Key=key
                )
            else:
                (BASE / "objects" / key).unlink(missing_ok=True)
        except Exception:
            # A blob left behind is harmless; the catalog no longer points at it.
            pass


def _delete_model(p, m, found):
    t = p["tenant"]
    _purge(t, found, [("models", m["id"])])
    audit(t, p["actor"], "model.deleted", m["id"])
    return {
        "deleted": m["id"],
        "removed": _summary(found),
    }


@r.get("/models/{mid}/dependencies")
def model_dependencies(mid: str, req: Request):
    """What deleting this model would remove."""
    p = principal(req)
    m = object_for(p, "models", mid)
    return _model_impact(p, m)[1]


@r.delete("/models/{mid}")
def delete_model(mid: str, req: Request, confirm: str = ""):
    """Delete a model with its sources, builds, deployments, evaluations and feedback."""
    p = principal(req)
    permit(p, "author", "operator")
    m = object_for(p, "models", mid)
    if confirm != mid:
        fail(422, "Type the model id to confirm deletion")
    found, impact = _model_impact(p, m)
    if impact["running_jobs"]:
        fail(409, "Wait for this model's running jobs to finish, then delete it")
    return _delete_model(p, m, found)


def _project_impact(p, project):
    t = p["tenant"]
    models = [m for m in listing(t, "models") if m.get("project") == project["id"]]
    per_model = [(m, *_model_impact(p, m)) for m in models]
    model_rows = {
        (k, row["id"]) for _, found, _ in per_model for k, rows in found.items() for row in rows
    }
    other = {}
    for kind, rows in _matching(t, _project_filter(project["id"])).items():
        rows = [row for row in rows if (kind, row["id"]) not in model_rows]
        if rows:
            other[kind] = rows
    running = [j for _, _, i in per_model for j in i["running_jobs"]] + _blocking_jobs(other)
    return per_model, other, {
        "project": {"id": project["id"], "name": project.get("name")},
        "models": [i for _, _, i in per_model],
        "dependencies": _summary(other),
        "running_jobs": running,
    }


def _may_delete_project(p, project):
    if p["role"] != "admin" and project.get("owner") != p["actor"]:
        fail(403, "Only the project owner or an administrator can delete a project")


@r.get("/projects/{pid}/dependencies")
def project_dependencies(pid: str, req: Request):
    """What deleting this project would remove, model by model."""
    p = principal(req)
    project = object_for(p, "projects", pid)
    return _project_impact(p, project)[2]


@r.delete("/projects/{pid}")
def delete_project(pid: str, req: Request, confirm: str = ""):
    """Delete every model in the project (with their dependencies), then the project."""
    p = principal(req)
    permit(p, "author", "operator")
    project = object_for(p, "projects", pid)
    _may_delete_project(p, project)
    if confirm != pid:
        fail(422, "Type the project id to confirm deletion")
    per_model, other, impact = _project_impact(p, project)
    if impact["running_jobs"]:
        fail(409, "Wait for running jobs in this project to finish, then delete it")
    t = p["tenant"]
    deleted_models = []
    for m, found, _ in per_model:
        _delete_model(p, m, found)
        deleted_models.append(m["id"])
    _purge(t, other, [("projects", pid)])
    # Drop the project from scoped credentials and memberships. An emptied list
    # keeps meaning "no project", never "every project".
    for kind in ("keys", "grants"):
        for row in listing(t, kind):
            scoped = row.get("projects")
            if isinstance(scoped, list) and pid in scoped:
                put(
                    t,
                    kind,
                    {**row, "projects": [x for x in scoped if x != pid]},
                    row["id"],
                    row["rev"],
                )
    audit(t, p["actor"], "project.deleted", pid)
    return {
        "deleted": pid,
        "models": deleted_models,
        "removed": _summary(other),
    }
