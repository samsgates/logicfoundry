"""Approved capability bindings and idempotent downstream operations."""

import os, time, json, re
from urllib.parse import urlparse
import httpx
from jsonschema import validate as check, Draft202012Validator
from fastapi import APIRouter, Request
from .storage import *
from .access import principal, permit, object_for, scope

router = APIRouter(prefix="/lkm/v1")


def verify_endpoint(url):
    u = urlparse(url)
    fixture = os.getenv("LF_FIXTURE_URL", "http://127.0.0.1:8091").rstrip("/")
    if url.rstrip("/") in (fixture + "/outage", fixture + "/queue"):
        return
    if (
        u.scheme != "https"
        or u.username
        or u.password
        or u.fragment
        or u.hostname not in os.getenv("LF_CONNECTOR_HOSTS", "").split(",")
    ):
        fail(422, "Connector requires an operator-allowlisted HTTPS host")


@router.post("/tools")
def register(req: Request, b: dict):
    p = principal(req)
    permit(p, "admin")
    scope(p, b["project"])
    verify_endpoint(b["url"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", b["name"]):
        fail(422, "Invalid capability name")
    for s in ("parameters", "result"):
        Draft202012Validator.check_schema(b[s])
    if b.get("effect") not in ("read", "write"):
        fail(422, "Invalid effect class")
    if b.get("credential_env") and b["credential_env"] not in os.getenv(
        "LF_ALLOWED_SECRET_REFS", ""
    ).split(","):
        fail(403, "Secret reference unavailable")
    key = b["project"] + "." + b["name"]
    old = get(p["tenant"], "tools", key, True)
    return put(
        p["tenant"],
        "tools",
        {
            k: b.get(k)
            for k in (
                "name",
                "url",
                "project",
                "credential_env",
                "parameters",
                "result",
                "effect",
                "idempotent",
                "enabled",
            )
        },
        key,
        old["rev"] if old else None,
    )


def external(p, project, name, tool, args, operation=None, simulate=False):
    check(args, tool["parameters"])
    t = p["tenant"]
    binding = object_for(p, "tools", project + "." + name)
    if (
        not binding.get("enabled", True)
        or binding["parameters"] != tool["parameters"]
        or binding["result"] != tool["result"]
        or binding["effect"] != tool["effect"]
    ):
        fail(409, "Registered capability differs from model contract")
    if simulate:
        return {"status": "simulated", "arguments": args}
    verify_endpoint(binding["url"])
    is_write = binding["effect"] == "write"
    if is_write and not operation:
        fail(400, "Idempotency-Key required for writes")
    fingerprint = sha(canonical([binding["id"], args]))
    rid = sha(canonical([p["actor"], name, operation])) if is_write else ident()
    prior = get(t, "receipts", rid, True)
    if prior:
        if prior["fingerprint"] != fingerprint:
            fail(409, "Operation key reused with different arguments")
        return prior
    rec = put(
        t,
        "receipts",
        {
            "actor": p["actor"],
            "project": project,
            "case_id": args.get("case_id"),
            "name": name,
            "status": "pending",
            "fingerprint": fingerprint,
            "arguments": args,
            "expires": time.time() + tool.get("ttl", 300),
        },
        rid,
    )
    headers = {"Idempotency-Key": rid, "X-Connector-Tenant": t}
    if binding.get("credential_env"):
        headers["Authorization"] = "Bearer " + os.environ[binding["credential_env"]]
    elif binding["url"].startswith(
        os.getenv("LF_FIXTURE_URL", "http://127.0.0.1:8091").rstrip("/") + "/"
    ):
        headers["Authorization"] = "Bearer " + os.environ.get(
            "LF_FIXTURE_SECRET", "local-fixture"
        )
    try:
        with httpx.Client(timeout=5, follow_redirects=False, trust_env=False) as client:
            with client.stream(
                "POST", binding["url"], json=args, headers=headers
            ) as res:
                res.raise_for_status()
                raw = bytearray()
                for chunk in res.iter_bytes():
                    raw.extend(chunk)
                    if len(raw) > 65536:
                        raise ValueError("Response exceeds limit")
        data = json.loads(raw)
        check(data, tool["result"])
    except Exception:
        return (
            rec
            if is_write
            else put(t, "receipts", {**rec, "status": "unavailable"}, rid, rec["rev"])
        )
    return put(
        t, "receipts", {**rec, "status": "confirmed", "data": data}, rid, rec["rev"]
    )


@router.post("/tools/{name}/test")
def probe(name: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "admin")
    binding = object_for(p, "tools", b["project"] + "." + name)
    return external(
        p,
        b["project"],
        name,
        binding,
        b["arguments"],
        simulate=binding["effect"] == "write",
    )
