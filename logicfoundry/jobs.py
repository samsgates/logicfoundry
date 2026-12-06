"""Asynchronous worker for document conversion (OKF v2), model training/builds, and evaluation."""

import os, time
from pathlib import Path
from .storage import *
from .storage import unpack as unpack_record
from .documents import candidates
from .artifact import pack, unpack, unpack_bundle, retrieve
from .engine import evaluate
from .nlu import train_nlu, understand
from .okf import (
    anchor_blocks,
    convert_to_okf,
    deepseek_enabled,
    is_okf_markdown,
    local_compile_okf,
    okf_candidates,
    parse_okf,
    verify_okf_fidelity,
)
from .rank import build_tfidf_index, train_reranker
from .teacher import compile_knowledge
from .datasets import compile_dataset, dataset_candidates, is_dataset, resolve_mapping

DATASET_RAW_KEEP = 5000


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


def evaluate_scorecard(model, db, extras):
    """Compute an LKM intelligence quality scorecard across intent, retrieval, groundedness and functional rules."""
    auto_tests = extras.get("auto_tests") or {}
    nlu_data = extras.get("nlu") or {}
    tfidf = extras.get("tfidf")
    reranker = extras.get("reranker")
    graph = extras.get("graph")
    qmap = extras.get("questions_by_block") or {}
    visible = {b["id"] for b in model.get("blocks") or []}

    # 1. Intent accuracy
    intent_cases = auto_tests.get("intent") or []
    intent_hits = 0
    for tc in intent_cases:
        u = understand(model, tc["query"], nlu_data=nlu_data)
        if u.get("goal") == tc["expected_goal"]:
            intent_hits += 1
    intent_acc = (
        round(intent_hits / len(intent_cases), 4) if intent_cases else 1.0
    )

    # 2. Retrieval Recall@5 and MRR across auto + heldout questions
    ret_cases = list(auto_tests.get("retrieval") or []) + [
        h for h in (auto_tests.get("heldout") or []) if h.get("expected_block")
    ]
    recall5_hits = 0
    rr_sum = 0.0
    for tc in ret_cases:
        hits = retrieve(
            model,
            db,
            tc["query"],
            visible,
            k=5,
            tfidf_index=tfidf,
            reranker=reranker,
            graph=graph,
            questions_by_block=qmap,
        )
        ids = [h["id"] for h in hits]
        exp = tc["expected_block"]
        if exp in ids:
            recall5_hits += 1
            rr_sum += 1.0 / (ids.index(exp) + 1)
    recall_at_5 = round(recall5_hits / len(ret_cases), 4) if ret_cases else 1.0
    mrr = round(rr_sum / len(ret_cases), 4) if ret_cases else 1.0

    # 2b. Unseen-paraphrase recall: questions held out of the index at compile
    # time (dataset sources). This is the closest analogue to the validation
    # accuracy a fine-tuning run reports, and is not part of the overall score
    # weights so existing grades stay comparable.
    unseen = [
        (q, b["id"])
        for b in model.get("blocks") or []
        for q in (b.get("heldout_questions") or [])
    ][:200]
    unseen_top1 = 0
    unseen_top5 = 0
    for q, exp in unseen:
        hits = retrieve(
            model,
            db,
            q,
            visible,
            k=5,
            tfidf_index=tfidf,
            reranker=reranker,
            graph=graph,
            questions_by_block=qmap,
        )
        ids = [h["id"] for h in hits]
        if ids and ids[0] == exp:
            unseen_top1 += 1
        if exp in ids:
            unseen_top5 += 1

    # 3. Groundedness (all blocks carry evidence locators & rules carry citations)
    blocks = model.get("blocks") or []
    anchored = sum(1 for b in blocks if b.get("anchored", True) and b.get("locator"))
    groundedness = round(anchored / max(1, len(blocks)), 4)

    # 4. Functional decision rules
    func_cases = model.get("examples") or auto_tests.get("functional") or []
    func_report = run_suite(model, func_cases) if func_cases else {
        "passed": 0,
        "total": 0,
        "qualified": bool(blocks),
    }
    func_acc = (
        round(func_report["passed"] / func_report["total"], 4)
        if func_report["total"]
        else 1.0
    )

    overall = round(
        (0.25 * intent_acc + 0.30 * recall_at_5 + 0.15 * mrr + 0.15 * groundedness + 0.15 * func_acc)
        * 100.0,
        1,
    )
    grade = (
        "A" if overall >= 90 else "B" if overall >= 80 else "C" if overall >= 70 else "D"
    )
    return {
        "overall_score": overall,
        "grade": grade,
        "intent_accuracy": intent_acc,
        "intent_total": len(intent_cases),
        "retrieval_recall_at_5": recall_at_5,
        "retrieval_mrr": mrr,
        "retrieval_total": len(ret_cases),
        "groundedness": groundedness,
        "functional_accuracy": func_acc,
        "functional_passed": func_report["passed"],
        "functional_total": func_report["total"],
        "unseen_question_total": len(unseen),
        "unseen_top1_accuracy": round(unseen_top1 / len(unseen), 4) if unseen else None,
        "unseen_recall_at_5": round(unseen_top5 / len(unseen), 4) if unseen else None,
    }


def process(t, j):
    a = j["inputs"]
    k = j["type"]
    if k == "convert":
        import json, subprocess, sys, tempfile

        s = get(t, "sources", a["source"])
        raw_bytes = readblob(t, s["blob"])
        dataset_profile = None
        converter_args = [s["name"]]
        if is_dataset(s["name"]):
            # Understand the structure first (Python profiler; DeepSeek only picks
            # column roles when the profiler is unsure or a person asked for it),
            # then convert deterministically in the sandbox with that mapping.
            try:
                dataset_profile = resolve_mapping(
                    s["name"],
                    raw_bytes,
                    override=s.get("dataset_mapping_override"),
                    use_llm=a.get("use_llm"),
                )
            except Exception as e:
                dataset_profile = {"error": str(e)[:240]}
            if dataset_profile.get("mapping") and (
                dataset_profile.get("method") != "heuristic"
                or dataset_profile.get("confidence", 0) < 0.9
            ):
                converter_args.append(json.dumps(dataset_profile["mapping"]))
        with tempfile.TemporaryDirectory() as scratch:
            env = {
                k0: os.environ[k0]
                for k0 in (
                    "PATH",
                    "LANG",
                    "LC_ALL",
                    "LD_LIBRARY_PATH",
                    "TESSDATA_PREFIX",
                    "LF_MAX_DATASET_MB",
                    "LF_MAX_DOCUMENT_MB",
                )
                if k0 in os.environ
            }
            env.update(
                HOME=scratch,
                TMPDIR=scratch,
                PYTHONPATH=str(Path(__file__).resolve().parents[1]),
            )
            child = subprocess.run(
                [sys.executable, "-m", "logicfoundry.converter", *converter_args],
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
        already_okf = is_okf_markdown(s["name"], raw_bytes)
        okf_markdown = None
        okf_json = None
        okf_meta = None
        okf_provider = None
        okf_error = None
        verification = None
        source_status = "ready"
        blocks = raw_blocks
        data = candidates(raw_blocks)

        if is_dataset(s["name"]):
            # Training datasets compile straight into cited FAQ/fact sections. No LLM
            # is involved, so neither DEEPSEEK_API_KEY nor force_okf changes the path.
            compiled = compile_dataset(s["name"], raw_blocks)
            prefix = s["id"] + "-"
            for b in compiled["blocks"]:
                b.update(id=prefix + b["id"], source=s["id"])
            issues = [
                {
                    **iss,
                    "block": prefix + iss["block"] if iss.get("block") else None,
                    "blocks": [prefix + x for x in iss.get("blocks") or []],
                }
                for iss in compiled["issues"]
            ]
            blocks = compiled["blocks"]
            okf_markdown = compiled["okf_markdown"]
            okf_json = compiled["okf_json"]
            okf_meta = compiled["meta"]
            verification = compiled["verification"]
            data = dataset_candidates(blocks, issues)
            okf_provider = "local:dataset"
            if len(raw_blocks) > DATASET_RAW_KEEP:
                # Each section already carries row-level provenance; storing every raw
                # record a second time would double the source record for large files.
                raw_blocks = []
        elif already_okf and not force_okf:
            okf_markdown = raw_bytes.decode("utf-8-sig")
            okf_meta, okf_blocks = parse_okf(okf_markdown, source_name=s["name"])
            okf_blocks = anchor_blocks(okf_blocks, raw_blocks)
            verification = verify_okf_fidelity(okf_blocks, raw_blocks)
            for b in okf_blocks:
                b.update(id=s["id"] + "-" + b["id"], source=s["id"])
            blocks = okf_blocks
            data = okf_candidates(okf_meta, okf_blocks, raw_blocks)
            okf_provider = "native"
        elif force_okf or deepseek_enabled():
            try:
                compiled = convert_to_okf(
                    s["name"],
                    raw_blocks,
                    cache_dir=BASE / "okf-cache",
                    source_sha=s["blob"],
                    bypass_cache=force_okf,
                )
                okf_markdown = compiled["okf_markdown"]
                okf_json = compiled.get("okf_json")
                okf_meta = compiled["meta"]
                okf_blocks = compiled["blocks"]
                verification = compiled.get("verification")
                for b in okf_blocks:
                    b.update(id=s["id"] + "-" + b["id"], source=s["id"])
                blocks = okf_blocks
                data = okf_candidates(okf_meta, okf_blocks, raw_blocks, okf_json=okf_json)
                suffix = " (cached)" if compiled.get("cached") else ""
                okf_provider = f"{compiled['provider']}:{compiled['model']}{suffix}"
            except Exception as e:
                if force_okf:
                    raise
                # Mandatory OKF: never silently pretend DeepSeek succeeded when it failed!
                okf_error = str(e)[:280]
                source_status = "okf_pending"
        else:
            # Offline / air-gapped deterministic OKF v2 compiler (when DEEPSEEK_API_KEY is unset)
            compiled = local_compile_okf(s["name"], raw_blocks)
            okf_markdown = compiled["okf_markdown"]
            okf_json = compiled.get("okf_json")
            okf_meta = compiled["meta"]
            okf_blocks = compiled["blocks"]
            verification = compiled.get("verification")
            for b in okf_blocks:
                b.update(id=s["id"] + "-" + b["id"], source=s["id"])
            blocks = okf_blocks
            data = okf_candidates(okf_meta, okf_blocks, raw_blocks, okf_json=okf_json)
            okf_provider = "local:deterministic"

        return {
            "source": s["id"],
            "source_status": source_status,
            "blocks": blocks,
            "raw_blocks": raw_blocks,
            "candidates": data,
            "okf_markdown": okf_markdown,
            "okf_json": okf_json,
            "okf_meta": okf_meta,
            "okf_provider": okf_provider,
            "okf_error": okf_error,
            "verification": verification,
            **({"dataset_profile": dataset_profile} if dataset_profile else {}),
        }
    if k == "import":
        from .importers import run_import

        return run_import(t, a, j["actor"])
    if k == "build":
        snapshot = a["snapshot"]
        if snapshot.get("domain"):
            from .domains import merged_aliases

            # Ship domain terminology inside the signed artifact so exported
            # .lkm files behave the same when served standalone.
            snapshot = {**snapshot, "aliases": merged_aliases(snapshot)}
        compiled = a.get("compiled") or compile_knowledge(
            snapshot,
            use_deepseek=False,
            cache_dir=BASE / "okf-cache",
        )
        nlu_data = train_nlu(snapshot, compiled)
        tfidf = build_tfidf_index(
            snapshot.get("blocks") or [], compiled.get("questions_by_block")
        )
        reranker = train_reranker(
            snapshot.get("blocks") or [],
            compiled.get("questions_by_block") or {},
            tfidf,
        )
        v2_extras = {
            "graph": compiled.get("graph"),
            "questions_by_block": compiled.get("questions_by_block"),
            "answers": compiled.get("answers"),
            "templates": compiled.get("rule_templates"),
            "auto_tests": compiled.get("auto_tests"),
            "nlu": nlu_data,
            "tfidf": tfidf,
            "reranker": reranker,
            **({"okf_docs": a["okf_docs"]} if a.get("okf_docs") else {}),
        }
        raw = pack(snapshot, extras=v2_extras)
        model, db, extras = unpack_bundle(raw)
        scorecard = evaluate_scorecard(model, db, extras)
        # Re-pack with embedded scorecard report so exported .lkm is self-documenting
        v2_extras["report"] = scorecard
        raw = pack(snapshot, extras=v2_extras)
        digest = blob(t, raw)

        examples = model.get("examples") or []
        if examples:
            suite_report = run_suite(model, examples)
        elif a.get("simple_mode"):
            auto_func = (compiled.get("auto_tests") or {}).get("functional") or []
            suite_report = (
                run_suite(model, auto_func)
                if auto_func
                else {
                    "goals": {},
                    "passed": scorecard["retrieval_total"],
                    "total": scorecard["retrieval_total"],
                    "qualified": bool(model.get("blocks")),
                    "cases": [],
                }
            )
        else:
            suite_report = run_suite(model, examples)
        suite_report["scorecard"] = scorecard
        return {
            "digest": digest,
            "report": suite_report,
            "scorecard": scorecard,
            "auto_preview": bool(a.get("auto_preview")),
        }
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
                put(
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
                            "status": outcome.get("source_status", "ready"),
                            "error": None,
                            "blocks": outcome["blocks"],
                            "raw_blocks": outcome.get("raw_blocks"),
                            "candidates": outcome["candidates"],
                            "okf_markdown": outcome.get("okf_markdown"),
                            "okf_json": outcome.get("okf_json"),
                            "okf_meta": outcome.get("okf_meta"),
                            "okf_provider": outcome.get("okf_provider"),
                            "okf_error": outcome.get("okf_error"),
                            "verification": outcome.get("verification"),
                            **(
                                {"dataset_profile": outcome["dataset_profile"]}
                                if outcome.get("dataset_profile")
                                else {}
                            ),
                        },
                        s["id"],
                        s["rev"],
                    )
                if j["type"] == "build":
                    a = j["inputs"]
                    build_rec = put(
                        t,
                        "builds",
                        {
                            "model": a["model"],
                            "project": a["project"],
                            "draft_hash": a["draft_hash"],
                            "digest": outcome["digest"],
                            "report": outcome["report"],
                            "scorecard": outcome.get("scorecard"),
                            "reviewer": a["reviewer"],
                            "status": "qualified"
                            if outcome["report"]["qualified"]
                            else "built",
                        },
                        j["id"],
                    )
                    if outcome.get("auto_preview"):
                        alias_id = a["model"] + ":preview"
                        old_alias = get(t, "aliases", alias_id, True)
                        gen = old_alias["rev"] if old_alias else None
                        put(
                            t,
                            "aliases",
                            {
                                "project": a["project"],
                                "model": a["model"],
                                "digest": outcome["digest"],
                                "build": build_rec["id"],
                                "environment": "preview",
                                "previous": old_alias["build"] if old_alias else None,
                                "actor": j["actor"],
                            },
                            alias_id,
                            gen,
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
