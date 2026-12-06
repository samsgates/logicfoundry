"""Source retirement, temporal case observations, immutable release and membership tools."""

import time, os
from datetime import datetime, timezone
from fastapi import APIRouter, Request
from .storage import *
from .access import principal, scope, permit, object_for, itemlist, visible

r = APIRouter(prefix="/lkm/v1")


@r.post("/cases")
def create_case(req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    scope(p, b["project"])
    return put(
        p["tenant"],
        "cases",
        {
            "project": b["project"],
            "readers": b.get("readers"),
            "facts": b.get("facts", {}),
            "observations": b.get("observations", []),
        },
        b["case_id"],
    )


@r.post("/cases/{cid}/observations")
def add_observation(cid: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    case = object_for(p, "cases", cid)
    timestamp = datetime.now(timezone.utc).isoformat()
    if case.get("readers") is not None and p["actor"] not in case["readers"]:
        fail(404, "Case unavailable")
    if b["expected_revision"] != case["rev"]:
        fail(409, "Case changed")
    if b.get("valid_to") and b.get("valid_from", "") >= b["valid_to"]:
        fail(422, "Invalid validity interval")
    obs = {
        "field": b["field"],
        "value": b["value"],
        "authority": int(b.get("authority", 0)),
        "valid_from": b.get("valid_from", ""),
        "valid_to": b.get("valid_to", ""),
        "recorded_at": timestamp,
        "issuer": p["actor"],
        "evidence": b.get("evidence"),
    }
    return put(
        p["tenant"],
        "cases",
        {**case, "observations": [*case.get("observations", []), obs]},
        cid,
        case["rev"],
    )


@r.get("/models/{mid}/versions")
def versions(mid: str, req: Request):
    p = principal(req)
    object_for(p, "models", mid)
    return [
        {k: v.get(k) for k in ("id", "created_at", "status", "digest", "reviewer")}
        for v in itemlist(p, "builds")
        if v["model"] == mid
    ]


@r.get("/models/{mid}/reviews")
def reviews(mid: str, req: Request):
    p = principal(req)
    object_for(p, "models", mid)
    return [v for v in itemlist(p, "reviews") if v["model"] == mid]


@r.get("/deployments/{alias}/history")
def history(alias: str, req: Request):
    p = principal(req)
    object_for(p, "aliases", alias)
    return [v for v in itemlist(p, "history") if v["alias"] == alias]


@r.post("/builds/{bid}/withdraw")
def withdraw(bid: str, req: Request):
    p = principal(req)
    permit(p, "operator")
    b = object_for(p, "builds", bid)
    with tx(p["tenant"]):
        put(
            p["tenant"],
            "revoked",
            {"project": b["project"], "reason": "operator withdrawal"},
            b["digest"],
        )
        audit(p["tenant"], p["actor"], "revision.withdraw", bid)
    return {"withdrawn": b["digest"]}


@r.get("/keys")
def list_keys(req: Request):
    p = principal(req)
    permit(p, "admin")
    return [
        {k: v.get(k) for k in ("id", "actor", "role", "active", "projects", "rev")}
        for v in listing(p["tenant"], "keys")
        if not v.get("csrf")
    ]


@r.get("/projects")
def projects(req: Request, cursor: str = "", limit: int = 50):
    p = principal(req)
    vals = sorted(itemlist(p, "projects"), key=lambda v: v["id"])
    if not 1 <= limit <= 100:
        fail(422, "Limit must be 1–100")
    page = [v for v in vals if v["id"] > cursor][: limit + 1]
    return {
        "items": page[:limit],
        "next_cursor": page[limit - 1]["id"] if len(page) > limit else None,
    }


@r.post("/deployments/{alias}/shadow")
def shadow(alias: str, req: Request, b: dict):
    from .runtime import resolve
    from .extensions import witnesses
    from .artifact import unpack

    p = principal(req)
    permit(p, "operator", "auditor")
    a, d, m, db, allowed = resolve(p, alias)
    build = object_for(p, "builds", b["build"])
    if build["model"] != a["model"]:
        fail(409, "Cross-model comparison")
    candidate, _ = unpack(readblob(p["tenant"], build["digest"]))
    if len(allowed) != len(m["blocks"]) or any(
        v.get("source") and not visible(p, a["model"], v["source"])
        for v in candidate["blocks"]
    ):
        fail(403, "Restricted comparison")
    return {
        "baseline": d,
        "candidate": build["digest"],
        "mode": "simulate",
        "witnesses": witnesses(m, candidate),
    }


@r.get("/evaluation-sets/{sid}")
def case_set(sid: str, req: Request):
    p = principal(req)
    s = object_for(p, "sets", sid)
    if s["private"] and s["owner"] != p["actor"]:
        fail(404, "Suite unavailable")
    return s


@r.get("/sources/{sid}/blocks/{bid}/preview")
def preview(sid: str, bid: str, req: Request):
    """Resolve a selected evidence block against its original PDF revision."""
    from fastapi.responses import Response
    import fitz

    p = principal(req)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Source unavailable")
    b = next((b for b in s.get("blocks", []) if b["id"] == bid), None)
    if not b:
        fail(404, "Block unavailable")
    loc = b["locator"]
    if not s["name"].lower().endswith(".pdf") or not loc.get("bbox"):
        return {"text": b["text"], "locator": loc}
    with fitz.open(stream=readblob(p["tenant"], s["blob"]), filetype="pdf") as doc:
        page = doc[loc["page"] - 1]
        area = fitz.Rect(loc["bbox"]) + (-8, -8, 8, 8)
        area = area & page.rect
        if area.is_empty:
            fail(422, "Evidence region is empty")
        scale = min(2, 1400 / max(1, area.width), 1400 / max(1, area.height))
        image = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=area)
        return Response(image.tobytes("png"), media_type="image/png")
