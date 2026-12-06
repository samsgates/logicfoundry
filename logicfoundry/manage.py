import argparse, json, os, sys
from .storage import *
from .packs import equipment, lending
from .artifact import pack, unpack
from .jobs import run_suite


def seed():
    if os.getenv("LF_ENV") == "production":
        raise SystemExit("Demo seeding disabled in production")
    t = "demo"
    if not get("_system", "tenants", t, True):
        put("_system", "tenants", {}, t)
    if get(t, "projects", "lab", True):
        return
    with tx(t):
        put(t, "projects", {"name": "Domain workspace", "owner": "demo-author"}, "lab")
        for mid, title, m in [
            ("equipment-intake", "Equipment intake", equipment()),
            ("equipment-loans", "Equipment loans", lending()),
        ]:
            if mid == "equipment-intake":
                m["tools"]["route_case"] = {
                    "effect": "write",
                    "requires_goal": "route_notice",
                    "target_argument": "queue",
                    "output_field": "route",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "case_id": {"type": "string"},
                            "queue": {"enum": ["standard", "specialist"]},
                            "expected_revision": {"type": "integer"},
                        },
                        "required": ["case_id", "queue", "expected_revision"],
                        "additionalProperties": False,
                    },
                    "result": {
                        "type": "object",
                        "properties": {
                            "queue": {"type": "string"},
                            "revision": {"type": "integer"},
                            "operation_id": {"type": "string"},
                        },
                        "required": ["queue", "revision", "operation_id"],
                        "additionalProperties": False,
                    },
                }
            original = "\n".join(b["text"] for b in m["blocks"]).encode()
            sid = mid + "-policy"
            for b in m["blocks"]:
                b["source"] = sid
            put(
                t,
                "sources",
                {
                    "model": mid,
                    "project": "lab",
                    "name": title + " policy.md",
                    "blob": blob(t, original),
                    "size": len(original),
                    "status": "ready",
                    "readers": None,
                    "blocks": m["blocks"],
                    "candidates": {
                        "fields": {},
                        "goals": {},
                        "rules": [],
                        "issues": [],
                    },
                },
                sid,
            )
            h = sha(canonical(m))
            put(
                t,
                "models",
                {
                    "name": title,
                    "project": "lab",
                    "draft": m,
                    "author": "demo-author",
                    "approval": {
                        "actor": "demo-reviewer",
                        "approved": True,
                        "digest": h,
                    },
                },
                mid,
            )
            raw = pack(m)
            digest = blob(t, raw)
            report = run_suite(m, m["examples"])
            assert report["qualified"], report
            b = put(
                t,
                "builds",
                {
                    "project": "lab",
                    "model": mid,
                    "digest": digest,
                    "draft_hash": h,
                    "report": report,
                    "reviewer": "demo-reviewer",
                    "status": "qualified",
                },
            )
            put(
                t,
                "aliases",
                {
                    "project": "lab",
                    "model": mid,
                    "environment": "staging",
                    "digest": digest,
                    "build": b["id"],
                    "actor": "demo-operator",
                    "previous": None,
                },
                mid + ":staging",
            )
            for name, tool in m["tools"].items():
                url = os.getenv("LF_FIXTURE_URL", "http://127.0.0.1:8091") + (
                    "/outage" if tool["effect"] == "read" else "/queue"
                )
                put(
                    t,
                    "tools",
                    {
                        **tool,
                        "name": name,
                        "project": "lab",
                        "url": url,
                        "enabled": True,
                    },
                    "lab." + name,
                )
        put(
            t,
            "cases",
            {
                "project": "lab",
                "readers": None,
                "facts": {"incident_date": "2026-05-02", "notice_date": "2026-06-09"},
            },
            "C-1042",
        )
        put(
            t,
            "cases",
            {
                "project": "lab",
                "readers": None,
                "facts": {"incident_date": "2026-05-02", "notice_date": "2026-05-12"},
            },
            "C-1000",
        )
        for cid, staff in [("L-810", True), ("L-811", False)]:
            put(
                t,
                "cases",
                {
                    "project": "lab",
                    "aliases": ["Alex Chen"],
                    "readers": None,
                    "facts": {"staff": staff, "days": 14},
                },
                cid,
            )
        audit(t, "setup", "workspace.seeded", "lab")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command", choices=["init", "seed", "key", "member", "schema", "serve", "thinking"]
    )
    ap.add_argument(
        "target",
        nargs="?",
        help="Path to .lkm file for 'serve', or action (setup|start|status|benchmark) for 'thinking'",
    )
    ap.add_argument("--tenant", default="demo")
    ap.add_argument("--actor", default="local-developer")
    ap.add_argument("--role", default="developer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--no-verify", action="store_true", help="Skip Ed25519 verification for local testing")
    a = ap.parse_args()
    if a.command == "init":
        init()
    elif a.command == "seed":
        init()
        seed()
    elif a.command == "thinking":
        from .thinking import (
            ENGINE,
            ensure_gguf_model,
            ensure_llama_server_binary,
            start_thinking_server,
        )

        act = a.target or "status"
        if act == "setup":
            ensure_llama_server_binary(progress_cb=print)
            ensure_gguf_model(progress_cb=print)
            print(json.dumps(ENGINE.status(), indent=2))
        elif act == "start":
            print(json.dumps(start_thinking_server(auto_download=True, progress_cb=print), indent=2))
        elif act == "benchmark":
            print(json.dumps(ENGINE.benchmark(), indent=2))
        else:
            print(json.dumps(ENGINE.status(), indent=2))
    elif a.command == "serve":
        if not a.target:
            raise SystemExit("Usage: python -m logicfoundry.manage serve <model.lkm> [--port 8095]")
        import uvicorn
        from .standalone import create_standalone_app

        app = create_standalone_app(
            a.target,
            model_name=a.model_name,
            verify_signature=not a.no_verify,
        )
        uvicorn.run(app, host=a.host, port=a.port)
    elif a.command in ("member", "key"):
        if not get("_system", "tenants", a.tenant, True):
            put("_system", "tenants", {}, a.tenant)
        if a.command == "key":
            print(token(a.tenant, a.actor, a.role))
        else:
            put(
                "_system",
                "members",
                {"tenant": a.tenant, "actor": a.actor, "role": a.role, "active": True},
                sha((os.getenv("LF_OIDC_ISSUER", "") + "|" + a.actor).encode()),
            )
    else:
        from .app import create

        print(json.dumps(create().openapi(), indent=2))


if __name__ == "__main__":
    main()
