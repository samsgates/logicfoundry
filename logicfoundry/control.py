import copy, io, os, re, time
from fastapi import APIRouter, Request, UploadFile, File, Form, Response
from .storage import *
from .access import principal, permit, scope, object_for, itemlist, visible
from .engine import validate, evaluate
from .artifact import unpack
from .jobs import enqueue
from .packs import empty

r = APIRouter(prefix="/lkm/v1")


def write(p):
    permit(p, "author")


def record(req, k, body):
    p = principal(req)
    scope(p, body["project"])
    return put(p["tenant"], k, body)


def clean_slug(s):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", s):
        fail(422, "Use a lowercase slug")
    return s


def model_for(p, id):
    return object_for(p, "models", id)


def checked_draft(p, id):
    m = model_for(p, id)
    if any(
        b.get("source") and not visible(p, id, b["source"])
        for b in m["draft"]["blocks"]
    ):
        fail(403, "Draft contains restricted material")
    return m


def public_model(m):
    return {k: v for k, v in m.items() if k not in ("draft", "approval")}


@r.get("/workspace")
def workspace(req: Request):
    p = principal(req)
    return {
        "projects": itemlist(p, "projects"),
        "models": [public_model(m) for m in itemlist(p, "models")],
        "builds": [
            {k: v for k, v in b.items() if k != "report"} for b in itemlist(p, "builds")
        ],
        "deployments": itemlist(p, "aliases"),
        "jobs": [
            {k: j.get(k) for k in ("id", "type", "status", "created_at", "error")}
            for j in itemlist(p, "jobs")[:50]
        ],
    }


@r.post("/projects", status_code=201)
def project(req: Request, b: dict):
    p = principal(req)
    write(p)
    i = clean_slug(b.get("slug", ""))
    scope(p, i)
    return put(
        p["tenant"],
        "projects",
        {"name": str(b["name"])[:120], "owner": p["actor"], "language": "en"},
        i,
    )


@r.post("/models", status_code=201)
def model(req: Request, b: dict):
    p = principal(req)
    write(p)
    project = object_for(p, "projects", b["project"])
    i = clean_slug(b["slug"])
    return public_model(
        put(
            p["tenant"],
            "models",
            {
                "name": b["name"],
                "project": project["id"],
                "draft": empty(),
                "author": p["actor"],
                "approval": None,
            },
            i,
        )
    )


@r.get("/models/{mid}/draft")
def draft(mid: str, req: Request, res: Response):
    m = checked_draft(principal(req), mid)
    res.headers["ETag"] = str(m["rev"])
    return m


@r.patch("/models/{mid}/draft")
def edit(mid: str, req: Request, b: dict):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    if req.headers.get("if-match", "").strip('"') != str(m["rev"]):
        fail(409, "Refresh draft revision")
    d = b.get("draft", b)
    for key in ("fields", "goals", "rules", "blocks", "examples", "tools", "issues"):
        if key not in d:
            fail(422, "Missing draft field " + key)
    return put(
        p["tenant"],
        "models",
        {**m, "draft": d, "approval": None, "author": p["actor"]},
        mid,
        m["rev"],
    )


@r.post("/models/{mid}/sources", status_code=202)
async def upload(mid: str, req: Request, file: UploadFile = File(...)):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > 50 * 1024**2:
            fail(413, "File exceeds 50 MiB")
    if not file.filename or not re.search(
        r"\.(pdf|docx?|md|txt)$", file.filename, re.I
    ):
        fail(422, "Unsupported format")
    t = p["tenant"]
    digest = blob(t, bytes(data))
    previous = next(
        (
            s
            for s in itemlist(p, "sources")
            if s["model"] == mid and s["name"] == file.filename and s["blob"] == digest
        ),
        None,
    )
    if previous:
        return {"source": previous["id"], "job": previous.get("job")}
    versions = [
        s
        for s in itemlist(p, "sources")
        if s["model"] == mid and s["name"] == file.filename
    ]
    with tx(t):
        s = put(
            t,
            "sources",
            {
                "previous_version": versions[0]["id"] if versions else None,
                "version": len(versions) + 1,
                "model": mid,
                "project": m["project"],
                "name": file.filename,
                "blob": digest,
                "size": len(data),
                "status": "processing",
                "readers": None,
            },
        )
        j = enqueue(
            t,
            "convert",
            {"source": s["id"], "project": m["project"], "model": mid},
            p["actor"],
        )
        put(t, "sources", {**s, "job": j["id"]}, s["id"], s["rev"])
        return {"source": s["id"], "job": j["id"]}


@r.get("/models/{mid}/sources")
def sources(mid: str, req: Request):
    p = principal(req)
    model_for(p, mid)
    return [s for s in itemlist(p, "sources") if s["model"] == mid]


@r.get("/sources/{sid}/original")
def original(sid: str, req: Request):
    p = principal(req)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    return Response(
        readblob(p["tenant"], s["blob"]),
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment"},
    )


@r.get("/sources/{sid}/okf")
def source_okf(sid: str, req: Request):
    p = principal(req)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    md = s.get("okf_markdown")
    if not md:
        fail(404, "OKF document not generated for this source")
    stem = re.sub(r"\.[^.]+$", "", s["name"])
    return Response(
        md.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}.okf.md"'},
    )


@r.post("/sources/{sid}/convert-okf", status_code=202)
def convert_source_okf(sid: str, req: Request):
    p = principal(req)
    write(p)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    from .okf import deepseek_enabled

    if not deepseek_enabled():
        fail(400, "DEEPSEEK_API_KEY is not configured on the server")
    t = p["tenant"]
    with tx(t):
        j = enqueue(
            t,
            "convert",
            {
                "source": s["id"],
                "project": s["project"],
                "model": s["model"],
                "force_okf": True,
            },
            p["actor"],
        )
        put(
            t,
            "sources",
            {**s, "status": "processing", "error": None, "okf_error": None, "job": j["id"]},
            s["id"],
            s["rev"],
        )
        return {"source": s["id"], "job": j["id"]}


@r.get("/okf/status")
def okf_status(req: Request):
    principal(req)
    from .okf import deepseek_enabled, DEFAULT_MODEL

    return {
        "deepseek_configured": deepseek_enabled(),
        "model": os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
    }


@r.patch("/sources/{sid}")
def permissions(sid: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "admin")
    s = object_for(p, "sources", sid)
    return put(
        p["tenant"],
        "sources",
        {
            **s,
            **{k: b[k] for k in ("retired", "readers", "legal_hold") if k in b},
            **({"retired_at": time.time()} if b.get("retired") else {}),
        },
        sid,
        s["rev"],
    )


@r.post("/sources/{sid}/apply")
def apply_source(sid: str, req: Request):
    p = principal(req)
    write(p)
    s = object_for(p, "sources", sid)
    m = checked_draft(p, s["model"])
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    if s["status"] != "ready":
        fail(409, "Source is still processing")
    d = copy.deepcopy(m["draft"])
    old_ids = {b["id"] for b in d["blocks"]}
    new_block_ids = {b["id"] for b in s["blocks"]}
    if new_block_ids and new_block_ids <= old_ids:
        return m
    # If this source was previously applied (e.g. raw blocks before OKF conversion), replace its prior blocks/rules/goals cleanly.
    prev_source_ids = {b["id"] for b in d["blocks"] if b.get("source") == sid}
    if prev_source_ids:
        d["blocks"] = [b for b in d["blocks"] if b["id"] not in prev_source_ids]
        d["rules"] = [
            r for r in d["rules"] if not (set(r.get("evidence_ids", [])) & prev_source_ids)
        ]
        d["issues"] = [
            iss for iss in d["issues"] if iss.get("block") not in prev_source_ids
        ]
        d["goals"] = {
            gk: gv
            for gk, gv in d["goals"].items()
            if not (set(gv.get("evidence", [])) & prev_source_ids)
        }
    v = s["candidates"]
    d["blocks"] += s["blocks"]
    d["rules"] += v["rules"]
    d["issues"] += v["issues"]
    d["fields"].update(v["fields"])
    d["goals"].update(v["goals"])
    if v.get("aliases"):
        d.setdefault("aliases", {}).update(v["aliases"])
    from .window_template import infer_window

    derived = infer_window(d["blocks"])
    if derived:
        new_ids = {r["rule_id"] for r in derived["rules"]}
        d["rules"] = [r for r in d["rules"] if r["rule_id"] not in new_ids] + derived[
            "rules"
        ]
        for key, spec in derived["fields"].items():
            d["fields"].setdefault(key, spec)
        d["goals"].update(derived["goals"])
    return put(
        p["tenant"],
        "models",
        {**m, "draft": d, "author": p["actor"], "approval": None},
        m["id"],
        m["rev"],
    )


@r.post("/models/{mid}/reviews")
def review(mid: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "reviewer")
    m = checked_draft(p, mid)
    d = m["draft"]
    digest = sha(canonical(d))
    if b.get("digest", digest) != digest or b.get("revision") != m["rev"]:
        fail(409, "Review revision changed")
    if p["actor"] == m.get("author"):
        fail(403, "A distinct reviewer is required")
    if b.get("approve", True):
        if d["issues"]:
            fail(409, "Resolve outstanding dependencies")
        validate(d)
        if not d["goals"]:
            fail(409, "Define at least one goal")
        if any(
            v.get("disposition")
            not in ("approved", "illustrative", "reference", "excluded")
            for v in d["blocks"]
        ):
            fail(409, "Classify all source passages")
    approval = {
        "digest": digest,
        "actor": p["actor"],
        "reason": b.get("reason", ""),
        "approved": b.get("approve", True),
    }
    with tx(p["tenant"]):
        put(
            p["tenant"],
            "reviews",
            {
                **approval,
                "model": mid,
                "project": m["project"],
                "draft_revision": m["rev"],
                "snapshot_blob": blob(p["tenant"], canonical(d)),
            },
        )
        audit(p["tenant"], p["actor"], "model.review", mid)
        return public_model(
            put(p["tenant"], "models", {**m, "approval": approval}, mid, m["rev"])
        )


@r.post("/builds", status_code=202)
def build(req: Request, b: dict):
    p = principal(req)
    permit(p, "author", "operator", "reviewer")
    m = checked_draft(p, b["model"])
    approval = m.get("approval") or {}
    digest = sha(canonical(m["draft"]))
    if not approval.get("approved") or approval["digest"] != digest:
        fail(409, "Approve this draft before building")
    key = req.headers.get("Idempotency-Key")
    a = {
        "model": m["id"],
        "project": m["project"],
        "snapshot": m["draft"],
        "draft_hash": digest,
        "reviewer": approval["actor"],
    }
    with tx(p["tenant"]):
        cache = sha((p["actor"] + "|build|" + str(key)).encode())
        old = get(p["tenant"], "idem", cache, True) if key else None
        if old:
            if old["hash"] != digest:
                fail(409, "Idempotency key reused")
            return {
                "id": old["job"],
                "status": get(p["tenant"], "jobs", old["job"])["status"],
            }
        j = enqueue(p["tenant"], "build", a, p["actor"])
        if key:
            put(p["tenant"], "idem", {"hash": digest, "job": j["id"]}, cache)
        return {"id": j["id"], "status": j["status"]}


@r.get("/jobs/{jid}")
def job(jid: str, req: Request):
    p = principal(req)
    j = object_for(p, "jobs", jid)
    return {
        k: j.get(k) for k in ("id", "status", "type", "attempts", "error", "created_at")
    }


@r.post("/jobs/{jid}/cancel")
def cancel(jid: str, req: Request):
    p = principal(req)
    permit(p, "operator", "author")
    j = object_for(p, "jobs", jid)
    if j["status"] in ("accepted", "running"):
        put(p["tenant"], "jobs", {**j, "status": "canceled"}, jid, j["rev"])
    return job(jid, req)


@r.get("/builds/{bid}")
def get_build(bid: str, req: Request):
    p = principal(req)
    b = object_for(p, "builds", bid)
    checked_draft(p, b["model"])
    return b


@r.post("/evaluation-sets")
def case_set(req: Request, b: dict):
    p = principal(req)
    permit(p, "auditor", "reviewer", "author")
    m = checked_draft(p, b["model"])
    if not b["cases"]:
        fail(422, "Provide test cases")
    return put(
        p["tenant"],
        "sets",
        {
            "model": m["id"],
            "project": m["project"],
            "cases": b["cases"],
            "owner": p["actor"],
            "private": b.get("private", False),
        },
    )


@r.post("/evaluations", status_code=202)
def evaluation(req: Request, b: dict):
    p = principal(req)
    permit(p, "auditor", "reviewer", "author", "operator")
    v = object_for(p, "builds", b["build"])
    case = object_for(p, "sets", b["set"])
    if v["model"] != case["model"] or case["private"] and p["actor"] != case["owner"]:
        fail(403, "Evaluation scope mismatch")
    j = enqueue(
        p["tenant"],
        "evaluation",
        {
            "model": v["model"],
            "project": v["project"],
            "cases": case["cases"],
            "digest": v["digest"],
            "set": case["id"],
            "private": case["private"],
        },
        p["actor"],
    )
    return {"id": j["id"], "status": j["status"]}


@r.get("/evaluations/{eid}")
def evaluated(eid: str, req: Request):
    p = principal(req)
    j = object_for(p, "jobs", eid)
    if (
        j["type"] != "evaluation"
        or j["inputs"].get("private")
        and j["actor"] != p["actor"]
    ):
        fail(404, "Resource unavailable")
    checked_draft(p, j["inputs"]["model"])
    return {"status": j["status"], "result": j.get("result")}


def promote(p, b, env, expected):
    b = object_for(p, "builds", b["id"])
    t = p["tenant"]
    if env not in ("development", "staging", "production"):
        fail(422, "Unknown environment")
    if b["status"] != "qualified":
        fail(409, "Passing functional qualification required")
    if env == "production" and not get(t, "production_signoff", b["digest"], True):
        fail(409, "Independent pilot sign-off required")
    if get(t, "revoked", b["digest"], True):
        fail(409, "Withdrawn model digest")
    unpack(readblob(t, b["digest"]))
    alias = b["model"] + ":" + env
    with tx(t):
        old = get(t, "aliases", alias, True)
        generation = old["rev"] if old else 0
        if expected != generation:
            fail(409, "Alias generation changed")
        body = {
            "project": b["project"],
            "model": b["model"],
            "digest": b["digest"],
            "build": b["id"],
            "environment": env,
            "previous": old["build"] if old else None,
            "actor": p["actor"],
        }
        new = put(t, "aliases", body, alias, generation or None)
        put(t, "history", {**body, "alias": alias, "generation": new["rev"]})
        audit(t, p["actor"], "deploy." + env, alias)
        return new


@r.post("/deployments")
def deploy(req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    return promote(
        p,
        object_for(p, "builds", b["build"]),
        b["environment"],
        b["expected_generation"],
    )


@r.post("/deployments/{alias}/rollback")
def rollback(alias: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    a = object_for(p, "aliases", alias)
    if not a.get("previous"):
        fail(409, "No previous deployment")
    return promote(
        p,
        object_for(p, "builds", a["previous"]),
        a["environment"],
        b["expected_generation"],
    )


@r.get("/builds/{bid}/export")
def export(bid: str, req: Request):
    p = principal(req)
    permit(p, "author", "reviewer", "operator")
    b = object_for(p, "builds", bid)
    checked_draft(p, b["model"])
    raw = readblob(p["tenant"], b["digest"])
    model, _ = unpack(raw)
    if any(
        x.get("source") and not visible(p, b["model"], x["source"])
        for x in model["blocks"]
    ):
        fail(403, "Bundle contains restricted evidence")
    return Response(
        raw,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=model.lkm"},
    )


@r.post("/models/{mid}/import")
async def import_bundle(mid: str, req: Request, file: UploadFile = File(...)):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    raw = await file.read(160 * 1024**2 + 1)
    if len(raw) > 160 * 1024**2:
        fail(413, "Bundle too large")
    d, _ = unpack(raw)
    return put(
        p["tenant"],
        "models",
        {**m, "approval": None, "author": p["actor"], "draft": d},
        mid,
        m["rev"],
    )


@r.get("/audit")
def audits(req: Request, offset: int = 0):
    p = principal(req)
    permit(p, "admin")
    return listing(p["tenant"], "audit")[max(0, offset) : max(0, offset) + 100]


@r.post("/keys")
def issue(req: Request, b: dict):
    p = principal(req)
    permit(p, "admin")
    return {"key": token(p["tenant"], b["name"], "developer", b["projects"])}


@r.delete("/keys/{kid}")
def revoke(kid: str, req: Request):
    p = principal(req)
    permit(p, "admin")
    k = get(p["tenant"], "keys", kid)
    put(p["tenant"], "keys", {**k, "active": False}, kid, k["rev"])
    return {"revoked": True}
