"""Model comparison, deployment evidence, connector actions and administration."""

import copy, itertools, json, time
from fastapi import APIRouter, Request
from .storage import *
from .access import principal, permit, scope, object_for, visible
from .control import checked_draft
from .artifact import unpack
from .engine import evaluate
from .connectors import external, verify_endpoint
from .runtime import resolve, casefacts

r = APIRouter(prefix="/lkm/v1")


def witnesses(old, new):
    cases = [*old.get("examples", []), *new.get("examples", [])]
    extra = []
    thresholds = {}

    def walk(n):
        args = n.get("args", [])
        if (
            len(args) == 2
            and args[0].get("op") == "ref"
            and args[1].get("type") == "integer"
        ):
            thresholds.setdefault(args[0]["path"].removeprefix("case."), set()).add(
                args[1]["value"]
            )
        for child in args:
            walk(child)

    for rule in old["rules"] + new["rules"]:
        walk(rule["when"])
    for c in cases:
        for k, vs in thresholds.items():
            for val in vs:
                for delta in (-1, 0, 1):
                    extra.append({**c, "facts": {**c["facts"], k: val + delta}})
    found = []
    seen = set()
    for c in (cases + extra)[:10000]:
        g = c["goal"]
        f = c["facts"]
        key = canonical([g, f])
        if key in seen:
            continue
        seen.add(key)
        a = evaluate(old, g, f)
        b = evaluate(new, g, f)
        if (a["status"], a["output"]) != (b["status"], b["output"]):
            found.append({"goal": g, "facts": f, "before": a, "after": b})
    return found


@r.get("/models/{mid}/compare")
def compare(mid: str, baseline: str, req: Request):
    p = principal(req)
    m = checked_draft(p, mid)
    b = object_for(p, "builds", baseline)
    if b["model"] != mid:
        fail(409, "Select a build of the same model")
    old, _ = unpack(readblob(p["tenant"], b["digest"]))
    if any(x.get("source") and not visible(p, mid, x["source"]) for x in old["blocks"]):
        fail(403, "Baseline evidence unavailable")
    return {"witnesses": witnesses(old, m["draft"])}


def prepare_action(p, b):
    permit(p, "developer", "operator")
    a, d, m, idx, allowed = resolve(p, b["model"])
    name = b["name"]
    tool = m["tools"].get(name, {})
    if tool.get("effect") != "write":
        fail(422, "Model must declare the write capability")
    args = b["arguments"]
    facts = casefacts(p, a, args["case_id"])
    goal = tool["requires_goal"]
    if any(
        e not in allowed
        for rule in m["rules"]
        if rule["goal"] == goal
        for e in rule["evidence_ids"]
    ):
        fail(403, "Insufficient evidence")
    if b.get("mode") != "simulate" and not get(p["tenant"], "writes", a["id"], True):
        fail(403, "Live writes are disabled")
    decision = evaluate(m, goal, facts)
    if (
        decision["status"] != "answered"
        or args[tool["target_argument"]] != decision["output"][tool["output_field"]]
    ):
        fail(409, "Proposed action requires a current matching decision")
    return a, d, tool, args


@r.post("/actions")
def action(req: Request, b: dict):
    p = principal(req)
    a, d, tool, args = prepare_action(p, b)
    if b.get("mode") == "simulate":
        return {"status": "simulated", "arguments": args}
    rec = external(
        p, a["project"], b["name"], tool, args, req.headers.get("Idempotency-Key")
    )
    return {
        "status": "action_completed"
        if rec["status"] == "confirmed"
        else "action_pending",
        "receipt": rec["id"],
        "result": rec.get("data"),
    }


@r.post("/deployments/{alias}/writes")
def writes(alias: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    a = object_for(p, "aliases", alias)
    t = p["tenant"]
    old = get(t, "writes", alias, True)
    if not b.get("enabled"):
        if old:
            with tx(t) as c:
                c.execute(delete(records).where(clause(t, "writes", alias)))
        return {"enabled": False}
    return put(
        t,
        "writes",
        {"project": a["project"], "actor": p["actor"]},
        alias,
        old["rev"] if old else None,
    )


@r.get("/receipts/{rid}")
def receipt(rid: str, req: Request):
    p = principal(req)
    v = object_for(p, "receipts", rid)
    if v["actor"] != p["actor"] and p["role"] != "admin":
        fail(403, "Receipt unavailable")
    return v


@r.post("/receipts/{rid}/reconcile")
def reconcile(rid: str, req: Request):
    import httpx

    p = principal(req)
    permit(p, "operator")
    rec = object_for(p, "receipts", rid)
    if rec["status"] != "pending":
        return rec
    binding = object_for(p, "tools", rec["project"] + "." + rec["name"])
    fixture = os.getenv("LF_FIXTURE_URL", "http://127.0.0.1:8091").rstrip("/")
    if binding["url"] != fixture + "/queue":
        return {
            "status": "pending",
            "reason": "Manual downstream reconciliation required",
        }
    resp = httpx.get(
        fixture + "/operations/" + rid,
        headers={
            "Authorization": "Bearer "
            + os.getenv("LF_FIXTURE_SECRET", "local-fixture"),
            "X-Connector-Tenant": p["tenant"],
        },
        timeout=5,
        trust_env=False,
    )
    if resp.status_code == 404:
        return rec
    data = resp.raise_for_status().json()
    return put(
        p["tenant"],
        "receipts",
        {**rec, "status": "confirmed", "data": data},
        rid,
        rec["rev"],
    )


@r.post("/builds/{bid}/pilot-signoff")
def signoff(bid: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "auditor")
    v = object_for(p, "builds", bid)
    if p["actor"] == v["reviewer"] or v["status"] != "qualified":
        fail(409, "Independent qualification required")
    j = object_for(p, "jobs", b["evaluation"])
    if (
        j["type"] != "evaluation"
        or not j["inputs"].get("private")
        or j["inputs"]["digest"] != v["digest"]
        or not j.get("result", {}).get("qualified")
    ):
        fail(409, "Passing independent evaluation required")
    if (
        j["result"]["total"] < 299
        or not b.get("evidence_uri")
        or not b.get("attestation")
    ):
        fail(409, "Independent pilot evidence and reviewer attestation required")
    from .quality import assess

    rows = b.get("judgments", [])
    if len(rows) != j["result"]["total"] or len(
        {x.get("case_index") for x in rows}
    ) != len(rows):
        fail(422, "Supply one independent judgment for each evaluated case")
    for row in rows:
        index = row["case_index"]
        if type(index) is not int or index < 0 or index >= len(rows):
            fail(422, "Invalid judgment index")
        if row.get("correct") and not j["result"]["cases"][index]["passed"]:
            fail(409, "Adjudication conflicts with an observed failure")
    report = assess(rows)
    if not report["qualified"]:
        fail(409, "Pilot gates unmet or evidence insufficient")
    return put(
        p["tenant"],
        "production_signoff",
        {
            "actor": p["actor"],
            "project": v["project"],
            "evaluation": j["id"],
            "evidence_uri": b["evidence_uri"],
            "attestation": b["attestation"],
            "metrics": report,
        },
        v["digest"],
    )


@r.post("/members")
def member(req: Request, b: dict):
    from .access import ROLES

    p = principal(req)
    permit(p, "admin")
    if b["role"] not in ROLES:
        fail(422, "Unknown role")
    tenant = p["tenant"]
    actor = b["subject"]
    issuer = os.getenv("LF_OIDC_ISSUER", "")
    i = sha((issuer + "|" + actor).encode())
    old = get("_system", "members", i, True)
    if old and old["tenant"] != tenant:
        fail(409, "Identity is assigned elsewhere")
    put(
        "_system",
        "members",
        {
            "tenant": tenant,
            "role": b["role"],
            "actor": actor,
            "active": b.get("active", True),
        },
        i,
        old["rev"] if old else None,
    )
    prior = get(tenant, "grants", actor, True)
    return put(
        tenant,
        "grants",
        {
            "active": b.get("active", True),
            "projects": b.get("projects"),
            "role": b["role"],
        },
        actor,
        prior["rev"] if prior else None,
    )
