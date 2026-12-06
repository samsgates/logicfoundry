"""Durable asynchronous jobs, reproducible qualification and operator leases."""

import os, time
from .storage import *
from .storage import unpack as unpack_record
from .documents import extract, candidates
from .okf import deepseek_enabled, is_okf_markdown, convert_to_okf, parse_okf, okf_candidates
from .artifact import pack, unpack
from .engine import evaluate


def enqueue(t, kind, inputs, actor):
    return put(
        t,
        "jobs",
        {
            "type": kind,
            "inputs": inputs,
            "actor": actor,
            "status": "accepted",
            "attempts": 0,
        },
    )


def run_suite(model, cases):
    results = []
    for i, c in enumerate(cases):
        actual = evaluate(model, c["goal"], c.get("facts", {}), as_of=c.get("as_of"))
        ok = (
            actual["status"] == c["status"]
            and ("output" not in c or c["output"] == actual["output"])
            and set(c.get("citations", [])) <= set(actual["citations"])
        )
        results.append(
            {
                "case": i,
                "goal": c["goal"],
                "passed": ok,
                "expected": {k: c[k] for k in ("status", "output") if k in c},
                "actual": actual,
            }
        )
    goals = {}
    for row in results:
        g = goals.setdefault(row["goal"], {"passed": 0, "total": 0})
        g["passed"] += int(row["passed"])
        g["total"] += 1
    return {
        "goals": goals,
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "qualified": bool(results) and all(r["passed"] for r in results),
        "cases": results,
    }


def process(t, j):
    a = j["inputs"]
    k = j["type"]
    if k == "convert":
        import json, subprocess, sys, tempfile

        s = get(t, "sources", a["source"])
        raw_bytes = readblob(t, s["blob"])
        with tempfile.TemporaryDirectory() as scratch:
            env = {
                k: os.environ[k]
                for k in (
                    "PATH",
                    "LANG",
                    "LC_ALL",
                    "LD_LIBRARY_PATH",
                    "TESSDATA_PREFIX",
                )
                if k in os.environ
            }
            env.update(
                HOME=scratch,
                TMPDIR=scratch,
                PYTHONPATH=str(Path(__file__).resolve().parents[1]),
            )
            child = subprocess.run(
                [sys.executable, "-m", "logicfoundry.converter", s["name"]],
                cwd=scratch,
                input=raw_bytes,
                capture_output=True,
                timeout=600,
                env=env,
            )
            parsed = json.loads(child.stdout) if child.stdout else {}
            if child.returncode or "blocks" not in parsed:
                raise ValueError(
                    parsed.get("error", "Conversion failed or resource budget exceeded")
                )
            raw_blocks = parsed["blocks"]
        for b in raw_blocks:
            b.update(id=s["id"] + "-" + b["id"], source=s["id"])

        force_okf = bool(a.get("force_okf"))
        use_okf = a.get("use_okf", True)
        already_okf = is_okf_markdown(s["name"], raw_bytes)
        okf_markdown = None
        okf_meta = None
        okf_provider = None
        okf_error = None
        blocks = raw_blocks
        data = candidates(raw_blocks)

        if already_okf and not force_okf:
            try:
                okf_markdown = raw_bytes.decode("utf-8-sig")
                okf_meta, okf_blocks = parse_okf(okf_markdown, source_name=s["name"])
                for b in okf_blocks:
                    b.update(id=s["id"] + "-" + b["id"], source=s["id"])
                blocks = okf_blocks
                data = okf_candidates(okf_meta, okf_blocks, raw_blocks)
                okf_provider = "native"
            except Exception as e:
                okf_error = str(e)[:240]
        elif force_okf or (use_okf and deepseek_enabled()):
            try:
                compiled = convert_to_okf(s["name"], raw_blocks)
                okf_markdown = compiled["okf_markdown"]
                okf_meta = compiled["meta"]
                okf_blocks = compiled["blocks"]
                for b in okf_blocks:
                    b.update(id=s["id"] + "-" + b["id"], source=s["id"])
                blocks = okf_blocks
                data = okf_candidates(okf_meta, okf_blocks, raw_blocks)
                okf_provider = f"{compiled['provider']}:{compiled['model']}"
            except Exception as e:
                if force_okf:
                    raise
                okf_error = str(e)[:240]

        return {
            "source": s["id"],
            "blocks": blocks,
            "raw_blocks": raw_blocks,
            "candidates": data,
            "okf_markdown": okf_markdown,
            "okf_meta": okf_meta,
            "okf_provider": okf_provider,
            "okf_error": okf_error,
        }
    if k == "build":
        raw = pack(a["snapshot"])
        digest = blob(t, raw)
        model, _ = unpack(raw)
        return {"digest": digest, "report": run_suite(model, model.get("examples", []))}
    if k == "evaluation":
        m, _ = unpack(readblob(t, a["digest"]))
        return run_suite(m, a["cases"])
    raise ValueError("Unknown job type")


def work(t):
    now = time.time()
    from sqlalchemy import or_, and_, Float, cast

    state = records.c.body["status"].as_string()
    expiry = cast(records.c.body["expires"].as_string(), Float)
    next_time = cast(records.c.body["next_attempt"].as_string(), Float)
    eligible = or_(
        and_(state == "accepted", or_(next_time.is_(None), next_time <= now)),
        and_(state == "running", expiry < now),
    )
    with tx(t) as c:
        statement = (
            select(records)
            .where(clause(t, "jobs"), eligible)
            .order_by(records.c.ts, records.c.id)
            .limit(1)
        )
        if c.dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True)
        row = c.execute(statement).first()
        if not row:
            return False
        j = unpack_record(row)
        try:
            j = put(
                t,
                "jobs",
                {
                    **j,
                    "status": "running",
                    "attempts": j["attempts"] + 1,
                    "expires": now + 650,
                },
                j["id"],
                j["rev"],
            )
        except HTTPException:
            return False
    if j:
        try:
            outcome = process(t, j)
            with tx(t):
                done = put(
                    t,
                    "jobs",
                    {**j, "status": "succeeded", "result": outcome},
                    j["id"],
                    j["rev"],
                )
                if j["type"] == "convert":
                    s = get(t, "sources", outcome["source"])
                    put(
                        t,
                        "sources",
                        {
                            **s,
                            "status": "ready",
                            "error": None,
                            "blocks": outcome["blocks"],
                            "raw_blocks": outcome.get("raw_blocks"),
                            "candidates": outcome["candidates"],
                            "okf_markdown": outcome.get("okf_markdown"),
                            "okf_meta": outcome.get("okf_meta"),
                            "okf_provider": outcome.get("okf_provider"),
                            "okf_error": outcome.get("okf_error"),
                        },
                        s["id"],
                        s["rev"],
                    )
                if j["type"] == "build":
                    a = j["inputs"]
                    put(
                        t,
                        "builds",
                        {
                            "model": a["model"],
                            "project": a["project"],
                            "draft_hash": a["draft_hash"],
                            "digest": outcome["digest"],
                            "report": outcome["report"],
                            "reviewer": a["reviewer"],
                            "status": "qualified"
                            if outcome["report"]["qualified"]
                            else "built",
                        },
                        j["id"],
                    )
                audit(t, j["actor"], j["type"] + ".completed", j["id"])
        except Exception as e:
            try:
                message = str(e)[:320] or type(e).__name__
                transient = isinstance(e, (OSError, TimeoutError)) and j["attempts"] < 3
                with tx(t):
                    put(
                        t,
                        "jobs",
                        {
                            **j,
                            "status": "accepted" if transient else "failed",
                            "error": message,
                            "next_attempt": time.time() + 2 ** j["attempts"],
                        },
                        j["id"],
                        j["rev"],
                    )
                    if j["type"] == "convert" and not transient:
                        s = get(t, "sources", j["inputs"]["source"])
                        put(
                            t,
                            "sources",
                            {**s, "status": "failed", "error": message},
                            s["id"],
                            s["rev"],
                        )
            except HTTPException:
                pass
        return True
    return False


def worker():
    while True:
        any_work = False
        for tenant in [a["id"] for a in listing("_system", "tenants")]:
            any_work = work(tenant) or any_work
        if not any_work:
            time.sleep(0.4)


if __name__ == "__main__":
    worker()
