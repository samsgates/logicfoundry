import os
from fastapi import FastAPI, Request
from .storage import *

app = FastAPI(title="LogicFoundry fixture connector")


def tenant(req):
    import hmac

    if not hmac.compare_digest(
        req.headers.get("authorization", ""),
        "Bearer " + os.environ.get("LF_FIXTURE_SECRET", "local-fixture"),
    ):
        fail(401, "Connector credential required")
    return "fixture-" + req.headers.get("x-connector-tenant", "demo")


@app.post("/outage")
def outage(req: Request, b: dict):
    tenant(req)
    if b.get("case_id") != "C-1042":
        fail(404, "No verified record")
    return {"verified_outage": True}


@app.post("/queue")
def queue(req: Request, b: dict):
    t = tenant(req)
    key = req.headers.get("Idempotency-Key")
    if not key:
        fail(400, "Operation identity required")
    with tx(t):
        old = get(t, "operations", key, True)
        if old:
            if old["hash"] != sha(canonical(b)):
                fail(409, "Operation conflict")
            return old["result"]
        case = get(t, "cases", b["case_id"], True)
        if (case["rev"] if case else 0) != b["expected_revision"]:
            fail(409, "Case revision changed")
        saved = put(
            t,
            "cases",
            {"queue": b["queue"]},
            b["case_id"],
            case["rev"] if case else None,
        )
        res = {"queue": saved["queue"], "revision": saved["rev"], "operation_id": key}
        put(t, "operations", {"result": res, "hash": sha(canonical(b))}, key)
    if os.getenv("LF_TEST_LOST_ACK_CASE") == b["case_id"]:
        fail(503, "Fixture simulates a lost acknowledgement")
    return res


@app.get("/operations/{key}")
def state(key: str, req: Request):
    return get(tenant(req), "operations", key)["result"]
