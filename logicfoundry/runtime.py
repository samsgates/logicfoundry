"""Public inference APIs (LKM v2 CPU intelligence pipeline). All UI inference goes through this boundary."""

import copy, json, re, time
from functools import lru_cache
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from jsonschema import validate as check
from .storage import *
from .access import (
    principal as authorized_principal,
    scope,
    visible,
    visible_sources,
    object_for,
    itemlist,
    permit,
)
from .engine import active_evidence, evaluate, parse_query, result
from .artifact import unpack, unpack_bundle, retrieve
from .connectors import external
from .domains import (
    escalation_frame,
    escalation_result,
    get_profile,
    merged_aliases,
    redact_obj,
    threshold_for,
    with_disclaimer,
)
from .contracts import Evaluate, Retrieve, ChatRequest
from .compose import (
    compose_decision,
    compose_greeting,
    compose_retrieval,
    compose_unsupported,
    realize_json_output,
    stream_chunks,
)
from .nlu import _build_domain_vocab, train_nlu, understand
from .rank import (
    DEFAULT_ANSWERABILITY_THRESHOLD,
    build_tfidf_index,
    train_reranker,
)
from .teacher import compile_knowledge
from .thinking import (
    ENGINE as THINKING_ENGINE,
    hybrid_nlu_assist,
    hybrid_retrieve_with_expansion,
    hybrid_synthesize,
    thinking_mode,
    thinking_model_name,
)

r = APIRouter()

ALLOWED_SYSTEM_HINTS = {
    "be concise",
    "answer in english",
    "use citations",
    "be detailed",
    "use bullet points",
    "respond in json",
}


def principal(req):
    p = authorized_principal(req)
    from .limits import charge

    charge(p)
    return p


def _ensure_v2_extras(model, extras):
    """Ensure every loaded model (v1.0 or v2.0) has compiled NLU, TF-IDF, reranker, graph & templates cached in memory."""
    out = dict(extras or {})
    if not out.get("nlu") or not out.get("tfidf") or not out.get("reranker"):
        compiled = compile_knowledge(model, use_deepseek=False)
        out.setdefault("graph", compiled["graph"])
        out.setdefault("questions_by_block", compiled["questions_by_block"])
        out.setdefault("answers", compiled["answers"])
        out.setdefault("templates", compiled["rule_templates"])
        out.setdefault("nlu", train_nlu(model, compiled))
        tfidf = out.get("tfidf") or build_tfidf_index(
            model.get("blocks", []), out["questions_by_block"]
        )
        out["tfidf"] = tfidf
        out.setdefault(
            "reranker",
            train_reranker(model.get("blocks", []), out["questions_by_block"], tfidf),
        )
    if out["nlu"].get("version") == "nlu-v1.0":
        vocab = dict(out["nlu"].get("vocab", {}))
        vocab.update(_build_domain_vocab(model, {"graph": out.get("graph")}))
        out["nlu"] = {**out["nlu"], "version": "nlu-v1.1", "vocab": vocab}
    return out


@lru_cache(maxsize=12)
def load_bundle(t, d):
    model, idx, extras = unpack_bundle(readblob(t, d))
    if model.get("domain"):
        # Domain terminology sits under the model's own aliases (model wins).
        model["aliases"] = merged_aliases(model)
    return model, idx, _ensure_v2_extras(model, extras)


def load(t, d):
    model, idx, _ = load_bundle(t, d)
    return model, idx


def resolve_bundle(p, name, pinned=None):
    alias = object_for(p, "aliases", name)
    d = pinned or alias["digest"]
    if get(p["tenant"], "revoked", d, True):
        fail(409, "Model withdrawn")
    m, index, extras = load_bundle(p["tenant"], d)
    seen = visible_sources(p, alias["model"], m["blocks"])
    allowed = {
        b["id"] for b in m["blocks"] if not b.get("source") or seen[b["source"]]
    }
    return alias, d, m, index, allowed, extras


def resolve(p, name, pinned=None):
    alias, d, m, index, allowed, _ = resolve_bundle(p, name, pinned)
    return alias, d, m, index, allowed


def _persistable(t, d, res, facts):
    """Redact user-supplied personal data before a proof is written to storage.

    Evidence passages and rule outputs are kept verbatim; only the parts that echo
    the caller's own text (NLU telemetry and case facts) are redacted, following
    the model's domain profile.
    """
    try:
        model = load_bundle(t, d)[0]
    except Exception:
        return res, facts
    prof = get_profile(model.get("domain"))
    if not prof.redact:
        return res, facts
    stored = dict(res)
    pipeline = stored.get("pipeline")
    if isinstance(pipeline, dict) and "nlu" in pipeline:
        stored["pipeline"] = {**pipeline, "nlu": redact_obj(pipeline["nlu"], prof.redact)}
    return stored, redact_obj(facts, prof.redact)


def saveproof(p, a, d, res, facts):
    stored, stored_facts = _persistable(p["tenant"], d, res, facts)
    trace = put(
        p["tenant"],
        "proofs",
        {
            "actor": p["actor"],
            "project": a["project"],
            "alias": a["id"],
            "digest": d,
            "result": stored,
            "facts": stored_facts,
        },
    )
    return {**res, "trace_id": trace["id"]}


def casefacts(p, a, i, as_of=None, known_at=None):
    if not i:
        return {}
    v = object_for(p, "cases", i)
    if v.get("readers") is not None and p["actor"] not in v["readers"]:
        fail(404, "Case unavailable")
    if v["project"] != a["project"]:
        fail(404, "Case unavailable")
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    effective = (as_of or now)[:10]
    known = known_at or now
    grouped = {}
    for o in v.get("observations", []):
        if (
            o["recorded_at"] > known
            or o.get("valid_from", "") > effective
            or o.get("valid_to")
            and effective >= o["valid_to"]
        ):
            continue
        grouped.setdefault(o["field"], []).append(o)
    data = dict(v["facts"])
    for k, rows in grouped.items():
        highest = max(o["authority"] for o in rows)
        vals = {
            canonical(o["value"]): o["value"] for o in rows if o["authority"] == highest
        }
        data[k] = (
            next(iter(vals.values()))
            if len(vals) == 1
            else {"conflicting": list(vals.values())}
        )
    return data


def run(p, b, res, extra=None, pinned=None, client_tools=(), call_tool=True):
    a, d, m, idx, allowed = resolve(p, b["model"], pinned)
    goal = b["goal"]
    mode = b.get("mode", "inspect")
    if mode not in ("inspect", "live", "simulate"):
        fail(422, "Unknown execution mode")
    case_id = b.get("case_id")
    inputs = b.get("facts", {})
    trusted = casefacts(p, a, case_id, b.get("as_of"), b.get("known_at"))
    for k in inputs:
        if mode != "simulate" and (
            m["fields"].get(k, {}).get("authority") == "connector"
            or k in trusted
            and inputs[k] != trusted[k]
            or "derive" in m["fields"].get(k, {})
            and not m["fields"][k].get("self_reported")
        ):
            fail(403, "Input requires stronger authority")
    facts = {**inputs, **trusted, **(extra or {})}
    if mode == "simulate":
        facts.update(inputs)
    if case_id and "case_id" in m["fields"]:
        facts["case_id"] = case_id
    g = m["goals"].get(goal, {})
    dependencies = set(g.get("evidence", [])) | {
        e for rule in m["rules"] if rule["goal"] == goal for e in rule["evidence_ids"]
    }
    dependencies.update(
        e
        for a0 in m.get("relations", {}).get("facts", [])
        + m.get("relations", {}).get("rules", [])
        for e in a0["evidence_ids"]
    )
    policy_date = facts.get(g.get("effective_date_field", ""), b.get("as_of"))
    if not policy_date and any(
        x.get("valid_from") or x.get("valid_to")
        for x in m["rules"]
        if x["goal"] == goal
    ):
        ans = result("clarify", goal, question="Which effective date should I use?")
    elif not dependencies <= allowed:
        ans = result(
            "needs_evidence", goal, question="Required evidence is unavailable."
        )
    else:
        ans = evaluate(m, goal, facts, as_of=policy_date)
        name = ans.get("next_tool")
        if name and mode == "live" and call_tool and (tool := m["tools"].get(name)):
            args = {k: facts[v] for k, v in tool["bindings"].items() if v in facts}
            if len(args) != len(tool["bindings"]):
                ans.update(status="clarify", question="Which case should I check?")
            elif name in client_tools:
                inv = put(
                    p["tenant"],
                    "invocations",
                    {
                        "actor": p["actor"],
                        "project": a["project"],
                        "digest": d,
                        "alias": a["id"],
                        "name": name,
                        "case_id": case_id,
                        "arguments": args,
                        "request": b,
                        "expires": time.time() + 300,
                        "state": "waiting",
                        "case_revision": get(p["tenant"], "cases", case_id)["rev"]
                        if case_id
                        else None,
                    },
                )
                ans.update(
                    status="tool_required",
                    tool_call={
                        "id": inv["id"],
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    },
                )
            elif tool["effect"] == "read":
                receipt = external(p, a["project"], name, tool, args)
                if receipt["status"] == "confirmed":
                    facts[tool["supplies"]] = receipt["data"][tool["supplies"]]
                    ans = evaluate(m, goal, facts, as_of=policy_date)
                    ans.setdefault("steps", []).append(
                        {"type": "observation", "receipt": receipt["id"]}
                    )
    if ans["status"] == "answered":
        ans["citations"] = list(
            dict.fromkeys(
                ans["citations"]
                + [
                    e
                    for a0 in m.get("relations", {}).get("rules", [])
                    + m.get("relations", {}).get("facts", [])
                    for e in a0["evidence_ids"]
                ]
            )
        )
        extra_steps = [
            {"type": "source", "evidence_id": eid} for eid in ans["citations"]
        ]
        extra_steps.extend(
            {"type": "observed", "field": k, "value": v}
            for k, v in facts.items()
            if not str(k).startswith("__")
        )
        ans["steps"] = (
            extra_steps
            + ans["steps"]
            + [{"type": "conclusion", "output": ans["output"]}]
        )
    if (
        b.get("why_not") is not None
        and dependencies <= allowed
        and ans["status"] == "answered"
    ):
        from .engine import derive_case_facts, expression, Invalid, Missing

        derived_facts = derive_case_facts(m, facts)
        day = (policy_date or "")[:10]

        explanation = []
        for rule in m["rules"]:
            if rule["goal"] != goal or rule["then"] != b["why_not"]:
                continue
            if rule.get("valid_from", "") > day or (
                rule.get("valid_to") and day >= rule["valid_to"]
            ):
                continue
            try:
                holds = expression(rule["when"], derived_facts, m["fields"])
            except Missing as absent:
                explanation.append({"rule": rule["rule_id"], "missing": absent.key})
                continue
            except Invalid:
                explanation.append({"rule": rule["rule_id"], "unresolved": True})
                continue
            explanation.append(
                {
                    "rule": rule["rule_id"],
                    "condition_satisfied": bool(holds),
                    "condition": rule["when"],
                    "evidence_ids": rule["evidence_ids"],
                }
            )
        ans["alternative"] = explanation
    if mode == "simulate":
        ans["hypothetical"] = True
    ans = saveproof(p, a, d, ans, facts)
    res.headers.update({"X-LKM-Model-Digest": d, "X-LKM-Trace-ID": ans["trace_id"]})
    return ans


@r.post("/lkm/v1/evaluate")
def native(req: Request, b: Evaluate, res: Response):
    return run(principal(req), b.model_dump(exclude_none=True), res)


@r.post("/lkm/v1/retrieve")
def search(req: Request, b: Retrieve):
    b = b.model_dump(exclude_none=True)
    p = principal(req)
    a, d, m, db, allowed, extras = resolve_bundle(p, b["model"])
    allowed.intersection_update(active_evidence(m["blocks"], b.get("as_of")))
    return {
        "digest": d,
        "passages": retrieve(
            m,
            db,
            b["query"],
            allowed,
            min(100, max(1, int(b.get("limit", 8)))),
            concept_type=b.get("concept_type"),
            tags=b.get("tags"),
            tfidf_index=extras.get("tfidf"),
            reranker=extras.get("reranker"),
            graph=extras.get("graph"),
            questions_by_block=extras.get("questions_by_block"),
        ),
    }


@r.get("/lkm/v1/proofs/{pid}")
def proof(pid: str, req: Request):
    p = principal(req)
    v = object_for(p, "proofs", pid)
    if p["actor"] != v["actor"] and p["role"] not in ("auditor", "admin"):
        fail(404, "Proof unavailable")
    _, _, _, _, allowed = resolve(p, v["alias"], v["digest"])
    if not set(v["result"]["citations"]) <= allowed:
        fail(404, "Proof unavailable")
    if v["facts"].get("case_id"):
        casefacts(p, {"project": v["project"]}, v["facts"]["case_id"])
    return v


@r.get("/lkm/v1/evidence/{eid}")
def evidence(eid: str, model: str, req: Request):
    a, d, m, db, allowed = resolve(principal(req), model)
    if eid not in allowed:
        fail(404, "Evidence unavailable")
    return next(v for v in m["blocks"] if v["id"] == eid)


@r.get("/lkm/v1/models/{name}/capabilities")
def capabilities(name: str, req: Request):
    a, d, m, db, allowed, extras = resolve_bundle(principal(req), name)
    prompts = []
    for gname, g in m["goals"].items():
        if not g.get("auto_okf") and g.get("utterances"):
            prompts.append(g["utterances"][0])
    if len(prompts) < 6:
        for b in m["blocks"]:
            if b["id"] in allowed:
                for q in b.get("questions") or []:
                    if q not in prompts:
                        prompts.append(q)
                        break
            if len(prompts) >= 6:
                break
    return {
        "model": name,
        "digest": d,
        "format": extras.get("format", m.get("format", "lkm/1.0")),
        "intelligence": "lkm-v2",
        "goals": [k for k, g in m["goals"].items() if not g.get("auto_okf")],
        "language": "en",
        "tools": list(m["tools"]),
        "prompts": prompts[:6],
        "stream": True,
        "response_formats": ["text", "json_object", "json_schema"],
        "tool_choice": ["auto", "none"],
        "max_states": 2000,
        "thinking": {
            "model": thinking_model_name(),
            "mode": thinking_mode(),
            "live": THINKING_ENGINE.is_available(),
        },
    }


@r.get("/v1/models")
def models(req: Request):
    return {
        "object": "list",
        "data": [
            {
                "id": a["id"],
                "object": "model",
                "created": int(a["created_at"]),
                "owned_by": "logicfoundry",
            }
            for a in itemlist(principal(req), "aliases")
        ],
    }


def render(ans, *, facts=None, templates=None, dialogue_act="decision", style="normal"):
    return compose_decision(
        ans,
        facts=facts,
        templates=templates,
        dialogue_act=dialogue_act,
        style=style,
    )["text"]


def _extract_presentation(messages):
    style = "normal"
    want_json = False
    for x in messages:
        if x.get("role") == "system":
            hint = str(x.get("content", "")).lower().strip(". ")
            if hint not in ALLOWED_SYSTEM_HINTS:
                fail(400, "Unsupported presentation instruction")
            if hint == "be concise":
                style = "concise"
            elif hint == "be detailed":
                style = "detailed"
            elif hint == "use bullet points":
                style = "bullets"
            elif hint == "respond in json":
                want_json = True
    return style, want_json


def _match_why_not(model, goal, target_phrase):
    if not goal or not target_phrase:
        return None
    low = target_phrase.lower().strip()
    for rule in model.get("rules") or []:
        if rule["goal"] != goal:
            continue
        for v in (rule.get("then") or {}).values():
            sv = str(v).lower()
            if sv == low or sv in low or low in sv:
                return rule["then"]
    return None


@r.post("/v1/chat/completions")
def chat(req: Request, b: ChatRequest):
    b = b.model_dump(exclude_unset=True)
    p = principal(req)
    t = p["tenant"]
    res = Response()
    allowed_keys = {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "n",
        "stream",
        "response_format",
        "thinking",
    }
    effective_thinking = b.get("thinking") or thinking_mode()
    if (
        set(b) - allowed_keys
        or b.get("n", 1) != 1
        or b.get("tool_choice", "auto") not in ("auto", "none")
    ):
        fail(400, "Unsupported chat option")
    rf = b.get("response_format")
    if rf is not None:
        if not isinstance(rf, dict) or rf.get("type") not in (
            "text",
            "json_object",
            "json_schema",
        ):
            fail(400, "Unsupported response_format")
    messages = b.get("messages", [])
    if not isinstance(messages, list) or not messages or len(messages) > 100:
        fail(400, "Provide 1–100 text messages")
    if any(
        x.get("role") not in ("system", "assistant", "user", "tool") for x in messages
    ):
        fail(400, "Unsupported role")
    style, sys_json = _extract_presentation(messages)
    if sys_json and rf is None:
        rf = {"type": "json_object"}

    session = req.headers.get("x-lkm-conversation-id")
    state = None
    if session:
        state = object_for(p, "conversations", session)
        if (
            state["actor"] != p["actor"]
            or state["alias"] != b["model"]
            or state["expires"] < time.time()
        ):
            fail(409, "Invalid continuation")
    pinned = state["digest"] if state else None
    last = messages[-1]
    inv = None
    if last["role"] == "tool":
        inv = object_for(p, "invocations", last.get("tool_call_id", ""))
        if (
            inv["actor"] != p["actor"]
            or inv["alias"] != b["model"]
            or inv["expires"] < time.time()
        ):
            fail(409, "Invalid tool continuation")
        if inv.get("case_id") and get(t, "cases", inv["case_id"])["rev"] != inv.get(
            "case_revision"
        ):
            fail(409, "Case changed during tool execution")
        pinned = inv["digest"]
    a, d, m, db, allowed, extras = resolve_bundle(p, b["model"], pinned)
    names = []
    for item in b.get("tools", []):
        f = item["function"]
        tool = m["tools"].get(f["name"])
        if (
            item.get("type") != "function"
            or not tool
            or f["parameters"] != tool["parameters"]
        ):
            fail(400, "Unregistered function schema")
        names.append(f["name"])

    nlu_info = None
    composed_frame = None
    slm_json_fulfilled = False
    thinking_telemetry: dict = {
        "model": thinking_model_name(),
        "effort": effective_thinking,
        "live": THINKING_ENGINE.is_available() if effective_thinking != "off" else False,
        "stages": [],
        "slm_ms": 0.0,
    }
    last_topic = state.get("last_topic") if state else None
    last_entities = list(state.get("last_entities", [])) if state else []
    requested_mode = "live"

    if inv:
        if not any(
            x.get("role") == "assistant"
            and any(c.get("id") == inv["id"] for c in x.get("tool_calls", []))
            for x in messages
        ):
            fail(400, "Missing assistant tool call")
        data = json.loads(last["content"])
        fingerprint = sha(canonical(data))
        tool = m["tools"][inv["name"]]
        if inv["state"] == "done" and fingerprint != inv["hash"]:
            fail(409, "Conflicting duplicate tool result")
        base = inv["request"]
        facts = base.get("facts", {})
        goal = base["goal"]
        cid = inv["case_id"]
        receipt = get(t, "receipts", data.get("receipt_id", ""), True)
        trusted = (
            receipt
            and receipt["status"] == "confirmed"
            and receipt["project"] == a["project"]
            and receipt["actor"] == p["actor"]
            and receipt["case_id"] == cid
            and receipt["name"] == inv["name"]
            and receipt["expires"] >= time.time()
            and receipt["arguments"] == inv["arguments"]
        )
        extra = (
            {tool["supplies"]: receipt["data"][tool["supplies"]]}
            if trusted and tool["effect"] == "read"
            else {}
        )
        if tool["effect"] == "write":
            ans = result(
                "action_completed"
                if trusted and receipt.get("data")
                else "action_pending",
                goal,
                output=receipt["data"] if trusted else None,
            )
            ans = saveproof(p, a, d, ans, facts)
        else:
            if (
                not trusted
                and m["fields"][tool["supplies"]].get("authority") != "connector"
            ):
                check(data, tool["result"])
                extra = {tool["supplies"]: data[tool["supplies"]]}
            ans = run(p, base, res, extra, d, call_tool=False)
        if inv["state"] != "done":
            put(
                t,
                "invocations",
                {**inv, "hash": fingerprint, "state": "done"},
                inv["id"],
                inv["rev"],
            )
        composed_frame = compose_decision(
            ans,
            facts={**facts, **extra},
            templates=extras.get("templates"),
            style=style,
        )
    else:
        if last["role"] != "user" or not isinstance(last.get("content"), str):
            fail(400, "Expected user text or matching tool result")
        q = last["content"][:12000]
        profile = get_profile(m.get("domain"))
        # The small language model only ever sees redacted user text.
        slm_q = profile.redact_text(q)
        escalation = profile.check_escalation(q)

        visible_cases = [
            c
            for c in listing(t, "cases")
            if c["project"] == a["project"]
            and (c.get("readers") is None or p["actor"] in c["readers"])
        ]
        nlu_info = understand(
            m,
            q,
            nlu_data=extras.get("nlu"),
            state=state,
            messages=messages,
            cases=visible_cases,
        )
        # Stage 1 SLM assist (only fires when CPU NLU is ambiguous/uncertain)
        nlu_info, nlu_slm_meta = hybrid_nlu_assist(
            m,
            slm_q,
            nlu_info,
            state=state,
            effort="off" if escalation else effective_thinking,
        )
        if nlu_slm_meta.get("used"):
            thinking_telemetry["stages"].append("nlu")
            thinking_telemetry["slm_ms"] = round(
                thinking_telemetry["slm_ms"] + float(nlu_slm_meta.get("elapsed_ms", 0.0)), 1
            )
            thinking_telemetry["nlu_assist"] = nlu_slm_meta
        goal = nlu_info["goal"]
        alternatives = nlu_info["alternatives"]
        facts = dict(nlu_info["facts"])
        cid = nlu_info["case_id"]
        ambiguous_cases = nlu_info["ambiguous_cases"]
        requested_mode = nlu_info["mode"]
        dialogue_act = nlu_info["dialogue_act"]
        if nlu_info["matched_entities"]:
            last_entities = nlu_info["matched_entities"]

        # Never let implicit natural-language boolean extraction inject connector-authority fields in live mode
        if requested_mode != "simulate":
            for fk in list(facts.keys()):
                if (
                    m["fields"].get(fk, {}).get("authority") == "connector"
                    and not re.search(r"\b" + re.escape(fk) + r"\s*=", q, re.I)
                ):
                    facts.pop(fk, None)

        action_match = re.fullmatch(
            r"execute ([a-z][a-z0-9_]*) (\{.*\})", q.strip(), re.S
        )
        if action_match:
            from .extensions import prepare_action

            name = action_match[1]
            args = json.loads(action_match[2])
            act = {"model": b["model"], "name": name, "arguments": args}
            if b.get("tool_choice", "auto") == "none":
                fail(400, "This action needs tool execution")
            a, current, tool, args = prepare_action(p, act)
            if current != d:
                fail(409, "Deployment changed before action")
            cid = args.get("case_id")
            goal = tool["requires_goal"]
            facts = {}
            if name in names:
                record = put(
                    t,
                    "invocations",
                    {
                        "actor": p["actor"],
                        "project": a["project"],
                        "alias": a["id"],
                        "digest": d,
                        "name": name,
                        "case_id": cid,
                        "arguments": args,
                        "request": {
                            "model": b["model"],
                            "goal": goal,
                            "case_id": cid,
                            "facts": {},
                        },
                        "case_revision": get(t, "cases", cid)["rev"],
                        "expires": time.time() + 300,
                        "state": "waiting",
                    },
                )
                ans = result(
                    "tool_required",
                    goal,
                    tool_call={
                        "id": record["id"],
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    },
                )
            else:
                receipt = external(
                    p,
                    a["project"],
                    name,
                    tool,
                    args,
                    req.headers.get("Idempotency-Key"),
                )
                ans = result(
                    "action_completed"
                    if receipt["status"] == "confirmed"
                    else "action_pending",
                    goal,
                    output=receipt.get("data"),
                    steps=[{"type": "receipt", "receipt": receipt["id"]}],
                )
            ans = saveproof(p, a, d, ans, facts)
            composed_frame = compose_decision(ans, facts=facts, style=style)
        elif escalation:
            # Reviewed hand-off message: no retrieval, no SLM, no automated decision.
            composed_frame = escalation_frame(escalation)
            ans = escalation_result(escalation, profile)
            ans["pipeline"] = {
                "nlu": nlu_info,
                "composition": {"frame": "escalation", "style": style},
                "domain": {"profile": profile.id, "escalation": escalation.name},
            }
            goal = None
            ans = saveproof(p, a, d, ans, facts)
        elif ambiguous_cases:
            ans = result(
                "clarify",
                goal,
                missing=["case_id"],
                question="Which case did you mean: "
                + ", ".join(ambiguous_cases)
                + "?",
                pipeline={"nlu": nlu_info},
            )
            ans = saveproof(p, a, d, ans, {})
            composed_frame = compose_decision(ans, style=style)
        elif nlu_info["route"] == "greeting":
            composed_frame = compose_greeting(m)
            ans = result(
                "answered",
                "greeting",
                output={"answer": composed_frame["text"]},
                pipeline={
                    "nlu": nlu_info,
                    "composition": {"frame": "greeting", "style": style},
                },
            )
            ans = saveproof(p, a, d, ans, facts)
        elif nlu_info["route"] == "clarify_goal" and alternatives:
            ans = result(
                "clarify",
                None,
                question="Which goal did you mean: " + ", ".join(alternatives) + "?",
                pipeline={"nlu": nlu_info},
            )
            ans = saveproof(p, a, d, ans, facts)
            composed_frame = compose_decision(ans, style=style)
        elif not goal:
            # Stage 2: CPU Hybrid RAG + optional SLM query expansion when borderline
            valid_allowed = allowed & active_evidence(m["blocks"])
            reranker = extras.get("reranker") or {}
            passages, rag_slm_meta = hybrid_retrieve_with_expansion(
                m,
                db,
                nlu_info["effective_query"],
                valid_allowed,
                extras,
                dialogue_act=dialogue_act,
                k=5,
                effort=effective_thinking,
                slm_hint_query=nlu_info.get("slm_search_query"),
            )
            if rag_slm_meta.get("used"):
                thinking_telemetry["stages"].append("rag_expand")
                thinking_telemetry["slm_ms"] = round(
                    thinking_telemetry["slm_ms"] + float(rag_slm_meta.get("elapsed_ms", 0.0)), 1
                )
                thinking_telemetry["rag_expand"] = rag_slm_meta
            answer_threshold = threshold_for(
                profile,
                float(reranker.get("threshold", DEFAULT_ANSWERABILITY_THRESHOLD)),
            )
            top_score = passages[0]["score"] if passages else 0.0
            top_feats = passages[0].get("features", {}) if passages else {}
            # Require real lexical/semantic evidence (guards against out-of-scope hallucinations!)
            has_signal = bool(passages) and (
                top_score >= answer_threshold
                and (
                    top_feats.get("coverage", 0.0) >= 0.18
                    or top_feats.get("tfidf_cos", 0.0) >= 0.14
                    or top_feats.get("question_sim", 0.0) >= 0.20
                )
            )
            if has_signal and dialogue_act != "out_of_scope":
                chosen = [
                    x for x in passages if x["score"] >= top_score * 0.55
                ][:4]
                composed_frame = compose_retrieval(
                    nlu_info["effective_query"],
                    chosen,
                    dialogue_act=dialogue_act,
                    answer_bank=extras.get("answers"),
                    policy_lookup=nlu_info.get("policy_lookup", False),
                    style=style,
                )
                # Stage 3: Grounded Qwen3.5-0.8B synthesis + deterministic Fidelity Gate
                composed_frame, synth_meta = hybrid_synthesize(
                    slm_q,
                    composed_frame,
                    passages=chosen,
                    dialogue_act=dialogue_act,
                    style=style,
                    effort=effective_thinking,
                    response_format=rf,
                    cache_key_prefix=d,
                    is_decision_goal=False,
                )
                if synth_meta.get("used"):
                    thinking_telemetry["stages"].append("synthesis")
                    thinking_telemetry["slm_ms"] = round(
                        thinking_telemetry["slm_ms"] + float(synth_meta.get("elapsed_ms", 0.0)), 1
                    )
                    thinking_telemetry["tokens_per_sec"] = synth_meta.get("tokens_per_sec", 0.0)
                    thinking_telemetry["fidelity_verified"] = synth_meta.get("fidelity_verified")
                    thinking_telemetry["fidelity_fallback"] = synth_meta.get("fidelity_fallback")
                    thinking_telemetry["violations"] = synth_meta.get("violations", [])
                    thinking_telemetry["thinking_trace"] = synth_meta.get("thinking_trace", "")
                    thinking_telemetry["cached"] = synth_meta.get("cached", False)
                    slm_json_fulfilled = bool(synth_meta.get("slm_json_fulfilled"))
                elif synth_meta.get("skipped_reason"):
                    thinking_telemetry["skipped_reason"] = synth_meta["skipped_reason"]
                last_topic = chosen[0].get("title") or chosen[0]["id"]
                ans = result(
                    "answered",
                    "knowledge_retrieval",
                    output={
                        "answer": composed_frame["text"],
                        "passages": [
                            {
                                "id": x["id"],
                                "title": x.get("title"),
                                "summary": x.get("summary"),
                                "tags": x.get("tags", []),
                                "score": round(x["score"], 4),
                                "rrf_score": x.get("rrf_score"),
                                "expanded_via": x.get("expanded_via"),
                            }
                            for x in chosen
                        ],
                    },
                    citations=composed_frame["citations"],
                    steps=[
                        {
                            "type": "retrieval",
                            "evidence_id": x["id"],
                            "title": x.get("title") or x["id"],
                            "score": round(x["score"], 4),
                            "features": x.get("features"),
                        }
                        for x in chosen
                    ],
                    pipeline={
                        "nlu": nlu_info,
                        "retrieval": {
                            "threshold": answer_threshold,
                            "top_score": round(top_score, 4),
                            "candidates": [
                                {
                                    "id": x["id"],
                                    "title": x.get("title") or x["id"],
                                    "score": round(x["score"], 4),
                                    "rrf_score": x.get("rrf_score"),
                                    "features": x.get("features"),
                                }
                                for x in passages[:5]
                            ],
                        },
                        "composition": {
                            "frame": composed_frame["frame"],
                            "style": style,
                            "reasons": composed_frame["reasons"],
                        },
                        "thinking": thinking_telemetry,
                    },
                )
            else:
                composed_frame = compose_unsupported(m, passages[:3])
                ans = result(
                    "unsupported",
                    None,
                    question=composed_frame["text"],
                    pipeline={
                        "nlu": nlu_info,
                        "retrieval": {
                            "threshold": answer_threshold,
                            "top_score": round(top_score, 4),
                            "abstained": True,
                        },
                        "composition": {"frame": "unsupported", "style": style},
                        "thinking": thinking_telemetry,
                    },
                )
            ans = saveproof(p, a, d, ans, facts)
        else:
            why_not_payload = _match_why_not(
                m, goal, nlu_info.get("why_not_target")
            )
            base = {
                "model": b["model"],
                "goal": goal,
                "facts": facts,
                "case_id": cid,
                "mode": requested_mode,
                **({"why_not": why_not_payload} if why_not_payload else {}),
            }
            ans = run(
                p,
                base,
                res,
                pinned=d,
                client_tools=names,
                call_tool=b.get("tool_choice", "auto") != "none",
            )
            last_topic = goal.replace("_", " ")
            # Attach pipeline telemetry onto the saved proof result for Inspect drawer
            composed_frame = compose_decision(
                ans,
                facts=facts,
                templates=extras.get("templates"),
                dialogue_act=dialogue_act,
                style=style,
            )
            if ans.get("status") == "answered":
                cited_blocks = [
                    blk
                    for blk in m.get("blocks") or []
                    if blk["id"] in set(ans.get("citations") or [])
                ]
                composed_frame, synth_meta = hybrid_synthesize(
                    slm_q,
                    composed_frame,
                    passages=cited_blocks,
                    decision=ans.get("output") if isinstance(ans.get("output"), dict) else None,
                    facts=facts,
                    dialogue_act=dialogue_act,
                    style=style,
                    effort=effective_thinking,
                    response_format=rf,
                    cache_key_prefix=d,
                    is_decision_goal=True,
                )
                if synth_meta.get("used"):
                    thinking_telemetry["stages"].append("synthesis")
                    thinking_telemetry["slm_ms"] = round(
                        thinking_telemetry["slm_ms"] + float(synth_meta.get("elapsed_ms", 0.0)), 1
                    )
                    thinking_telemetry["tokens_per_sec"] = synth_meta.get("tokens_per_sec", 0.0)
                    thinking_telemetry["fidelity_verified"] = synth_meta.get("fidelity_verified")
                    thinking_telemetry["fidelity_fallback"] = synth_meta.get("fidelity_fallback")
                    thinking_telemetry["violations"] = synth_meta.get("violations", [])
                    thinking_telemetry["thinking_trace"] = synth_meta.get("thinking_trace", "")
                    thinking_telemetry["cached"] = synth_meta.get("cached", False)
                    slm_json_fulfilled = bool(synth_meta.get("slm_json_fulfilled"))
                elif synth_meta.get("skipped_reason"):
                    thinking_telemetry["skipped_reason"] = synth_meta["skipped_reason"]
            ans["pipeline"] = {
                "nlu": nlu_info,
                "composition": {
                    "frame": composed_frame["frame"],
                    "style": style,
                    "reasons": composed_frame["reasons"],
                },
                "thinking": thinking_telemetry,
            }
            try:
                saved_p = get(t, "proofs", ans["trace_id"])
                stored_ans, _ = _persistable(t, d, ans, {})
                put(
                    t,
                    "proofs",
                    {**saved_p, "result": stored_ans},
                    saved_p["id"],
                    saved_p["rev"],
                )
            except Exception:
                pass

    tc = ans.get("tool_call")
    if tc:
        rendered_content = None
    elif slm_json_fulfilled and composed_frame:
        rendered_content = composed_frame["text"]
    elif rf and rf.get("type") in ("json_object", "json_schema"):
        rendered_content = realize_json_output(
            composed_frame or compose_decision(ans, facts=facts, style=style),
            ans,
            nlu_info=nlu_info,
            facts=facts,
            response_format=rf,
        )
    else:
        rendered_content = (
            composed_frame["text"]
            if composed_frame
            else render(
                ans, facts=facts, templates=extras.get("templates"), style=style
            )
        )
        rendered_content = with_disclaimer(
            rendered_content,
            get_profile(m.get("domain")),
            ans.get("status"),
            ans.get("goal"),
        )

    body = {
        "actor": p["actor"],
        "project": a["project"],
        "alias": a["id"],
        "digest": d,
        "case_id": cid,
        "goal": goal,
        "facts": facts,
        "missing": ans.get("missing", []),
        "last_topic": last_topic,
        "last_entities": last_entities,
        "expires": time.time() + 3600,
    }
    if not inv and requested_mode == "simulate":
        original = state or {}
        for key, default in (
            ("case_id", None),
            ("goal", None),
            ("facts", {}),
            ("missing", []),
            ("last_topic", None),
            ("last_entities", []),
        ):
            body[key] = original.get(key, default)
    elif nlu_info and nlu_info.get("policy_lookup") and state and state.get("case_id"):
        for key in ("case_id", "goal", "facts", "missing"):
            body[key] = state.get(key)

    conversation = put(
        t,
        "conversations",
        body,
        state["id"] if state else None,
        state["rev"] if state else None,
    )
    headers = {
        "X-LKM-Trace-ID": ans["trace_id"],
        "X-LKM-Model-Digest": d,
        "X-LKM-Conversation-ID": conversation["id"],
        **(
            {"X-LKM-Thinking-Model": thinking_telemetry["model"]}
            if thinking_telemetry.get("stages")
            else {}
        ),
    }
    msg = {"role": "assistant", "content": rendered_content}
    if tc:
        msg["tool_calls"] = [tc]
    reason = "tool_calls" if tc else "stop"
    base_resp = {
        "id": "chatcmpl-" + ident(),
        "model": a["id"],
        "created": int(time.time()),
    }
    if not b.get("stream"):
        return JSONResponse(
            {
                **base_resp,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": reason}],
            },
            headers=headers,
        )

    def stream():
        def event(delta, end=None):
            return (
                "data: "
                + json.dumps(
                    {
                        **base_resp,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": end}],
                    }
                )
                + "\n\n"
            )

        yield event({"role": "assistant"})
        if tc:
            yield event(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": "",
                            },
                        }
                    ]
                }
            )
            yield event(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": tc["function"]["arguments"]},
                        }
                    ]
                }
            )
        else:
            for chunk in stream_chunks(msg["content"] or ""):
                yield event({"content": chunk})
        yield event({}, reason)
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)
