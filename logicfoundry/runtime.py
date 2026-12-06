"""Public inference APIs. All UI inference goes through this boundary."""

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
    object_for,
    itemlist,
    permit,
)
from .engine import evaluate, parse_query, result
from .artifact import unpack, retrieve
from .connectors import external
from .contracts import Evaluate, Retrieve, ChatRequest

r = APIRouter()


def principal(req):
    p = authorized_principal(req)
    from .limits import charge

    charge(p)
    return p


@lru_cache(maxsize=12)
def load(t, d):
    return unpack(readblob(t, d))


def resolve(p, name, pinned=None):
    alias = object_for(p, "aliases", name)
    d = pinned or alias["digest"]
    if get(p["tenant"], "revoked", d, True):
        fail(409, "Model withdrawn")
    m, index = load(p["tenant"], d)
    allowed = {
        b["id"]
        for b in m["blocks"]
        if not b.get("source") or visible(p, alias["model"], b["source"])
    }
    return alias, d, m, index, allowed


def saveproof(p, a, d, res, facts):
    trace = put(
        p["tenant"],
        "proofs",
        {
            "actor": p["actor"],
            "project": a["project"],
            "alias": a["id"],
            "digest": d,
            "result": res,
            "facts": facts,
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
        for a in m.get("relations", {}).get("facts", [])
        + m.get("relations", {}).get("rules", [])
        for e in a["evidence_ids"]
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
            {"type": "observed", "field": k, "value": v} for k, v in facts.items()
        )
        ans["steps"] = (
            extra_steps
            + ans["steps"]
            + [{"type": "conclusion", "output": ans["output"]}]
        )
    if b.get("why_not") is not None and dependencies <= allowed:
        from .engine import expression, Missing

        explanation = []
        for rule in m["rules"]:
            if rule["goal"] != goal or rule["then"] != b["why_not"]:
                continue
            try:
                holds = expression(rule["when"], facts, m["fields"])
            except Missing as absent:
                explanation.append({"rule": rule["rule_id"], "missing": absent.key})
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
    a, d, m, db, allowed = resolve(p, b["model"])
    day = (b.get("as_of") or __import__("datetime").date.today().isoformat())[:10]
    allowed.intersection_update(
        x["id"]
        for x in m["blocks"]
        if x.get("valid_from", "") <= day
        and (not x.get("valid_to") or day < x["valid_to"])
    )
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
    a, d, m, db, allowed = resolve(principal(req), name)
    return {
        "model": name,
        "digest": d,
        "goals": list(m["goals"]),
        "language": "en",
        "tools": list(m["tools"]),
        "prompts": [
            g.get("utterances", [name])[0]
            for name, g in m["goals"].items()
            if g.get("utterances")
        ],
        "stream": True,
        "tool_choice": ["auto", "none"],
        "max_states": 2000,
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


def render(ans):
    if ans["status"] == "action_pending":
        return "The operation is pending verification."
    if ans["status"] == "action_completed":
        return "Operation confirmed. " + json.dumps(ans["output"], sort_keys=True)
    if ans["status"] == "answered":
        out = ans["output"]
        txt = (
            out.get("answer")
            or out.get("description")
            or out.get("definition")
            or ". ".join(
                k.replace("_", " ").capitalize()
                + ": "
                + (", ".join(map(str, v)) if isinstance(v, list) else str(v))
                for k, v in out.items()
            )
        )
        return (
            ("Hypothetical result. " if ans.get("hypothetical") else "")
            + txt
            + ("  [" + ", ".join(ans["citations"]) + "]" if ans["citations"] else "")
        )
    return ans.get("question") or {
        "conflict": "The available records disagree. This case needs review.",
        "unsupported": "This question is outside the model’s supported goals.",
        "invalid_facts": "The supplied case facts are inconsistent.",
        "limit_reached": "The evaluation reached its resource limit.",
    }.get(ans["status"], "Additional evidence is required.")


@r.post("/v1/chat/completions")
def chat(req: Request, b: ChatRequest):
    b = b.model_dump(exclude_unset=True)
    p = principal(req)
    t = p["tenant"]
    res = Response()
    allowed_keys = {"model", "messages", "tools", "tool_choice", "n", "stream"}
    if (
        set(b) - allowed_keys
        or b.get("n", 1) != 1
        or b.get("tool_choice", "auto") not in ("auto", "none")
    ):
        fail(400, "Unsupported chat option")
    messages = b.get("messages", [])
    if not isinstance(messages, list) or not messages or len(messages) > 100:
        fail(400, "Provide 1–100 text messages")
    if any(
        x.get("role") not in ("system", "assistant", "user", "tool") for x in messages
    ):
        fail(400, "Unsupported role")
    if any(
        x.get("role") == "system"
        and x.get("content", "").lower().strip(". ")
        not in ("be concise", "answer in english", "use citations")
        for x in messages
    ):
        fail(400, "Unsupported presentation instruction")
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
    a, d, m, db, allowed = resolve(p, b["model"], pinned)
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
    else:
        if last["role"] != "user" or not isinstance(last.get("content"), str):
            fail(400, "Expected user text or matching tool result")
        q = last["content"][:12000]
        goal, alternatives = parse_query(
            m, re.sub(r"\b[a-z_]+\s*=\s*[\w.:-]+", "", q, flags=re.I)
        )
        facts = dict(state.get("facts", {})) if state else {}
        cid = state.get("case_id") if state else None
        case_matches = re.findall(r"\b[A-Za-z]{1,6}-\d+\b", q)
        possible_cases = set(case_matches)
        if not possible_cases:
            for case in listing(t, "cases"):
                if (
                    case["project"] != a["project"]
                    or case.get("readers") is not None
                    and p["actor"] not in case["readers"]
                ):
                    continue
                if any(
                    re.search(r"\b" + re.escape(alias) + r"\b", q, re.I)
                    for alias in case.get("aliases", [])
                ):
                    possible_cases.add(case["id"])
        ambiguous_cases = sorted(possible_cases) if len(possible_cases) > 1 else []
        if len(possible_cases) == 1:
            cid = next(iter(possible_cases)).upper()
        requested_mode = "simulate" if re.match(r"^what if\b", q, re.I) else "live"
        if (
            not goal
            and state
            and (
                requested_mode == "simulate"
                or q.lower().startswith(
                    ("actually", "correction", "why not", "change ")
                )
            )
        ):
            goal = state.get("goal")
        pending = state.get("missing", []) if state else []
        # Restore the goal on stateless SDK history replay for a follow-up.
        if not goal and not state and len(messages) > 1:
            for old in reversed(messages[:-1]):
                if old.get("role") == "user":
                    previous, _ = parse_query(m, str(old.get("content", "")))
                    if previous:
                        goal = previous
                        break
        if not goal and state and pending:
            goal = state["goal"]
        for k, spec in m["fields"].items():
            match = re.search(r"\b" + re.escape(k) + r"\s*=\s*([\w.:-]+)", q, re.I)
            if match:
                v = match[1]
                facts[k] = (
                    int(v)
                    if spec["type"] == "integer" and v.lstrip("-").isdigit()
                    else v.lower() == "true"
                    if spec["type"] == "boolean" and v.lower() in ("true", "false")
                    else v
                )
            if not match:
                aliases = [k.replace("_", " "), *spec.get("aliases", [])]
                pattern = "(?:" + "|".join(re.escape(alias) for alias in aliases) + ")"
                if spec["type"] in ("integer", "date"):
                    pat = (
                        r"(-?\d+)"
                        if spec["type"] == "integer"
                        else r"(\d{4}-\d{2}-\d{2})"
                    )
                    named = re.search(
                        r"\b" + pattern + r"\s+(?:(?:was|is|on|to)\s+)?" + pat, q, re.I
                    )
                    if named:
                        facts[k] = (
                            int(named[1]) if spec["type"] == "integer" else named[1]
                        )
        if (
            state
            and pending
            and pending[0] in m["fields"]
            and m["fields"][pending[0]]["type"] == "integer"
            and q.strip().isdigit()
        ):
            facts[pending[0]] = int(q.strip())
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
        elif ambiguous_cases:
            ans = saveproof(
                p,
                a,
                d,
                result(
                    "clarify",
                    goal,
                    missing=["case_id"],
                    question="Which case did you mean: "
                    + ", ".join(ambiguous_cases)
                    + "?",
                ),
                {},
            )
        elif not goal:
            if alternatives:
                ans = result(
                    "clarify",
                    None,
                    question="Which goal did you mean: "
                    + ", ".join(alternatives)
                    + "?",
                )
            else:
                # Zero-LLM OKF retrieval fallback: deterministically answer from authorized OKF passages.
                day = __import__("datetime").date.today().isoformat()
                valid_allowed = {
                    x["id"]
                    for x in m["blocks"]
                    if x["id"] in allowed
                    and x.get("valid_from", "") <= day
                    and (not x.get("valid_to") or day < x["valid_to"])
                }
                passages = retrieve(m, db, q, valid_allowed, k=3)
                if passages:
                    top_score = passages[0]["score"]
                    chosen = [
                        x for x in passages if x["score"] >= top_score * 0.65
                    ][:3]
                    formatted = []
                    for idx_p, x in enumerate(chosen):
                        title = (x.get("title") or "").strip()
                        summary = (x.get("summary") or "").strip()
                        text_body = (x.get("text") or "").strip()
                        if idx_p == 0:
                            body = text_body or summary
                        else:
                            body = summary or text_body
                        if title and not body.lower().startswith(title.lower()):
                            formatted.append(f"{title}: {body}")
                        else:
                            formatted.append(body)
                    ans = result(
                        "answered",
                        "knowledge_retrieval",
                        output={
                            "answer": "\n\n".join(formatted),
                            "passages": [
                                {
                                    "id": x["id"],
                                    "title": x.get("title"),
                                    "summary": x.get("summary"),
                                    "tags": x.get("tags", []),
                                    "score": round(x["score"], 4),
                                }
                                for x in chosen
                            ],
                        },
                        citations=[x["id"] for x in chosen],
                        steps=[
                            {
                                "type": "retrieval",
                                "evidence_id": x["id"],
                                "title": x.get("title") or x["id"],
                                "score": round(x["score"], 4),
                            }
                            for x in chosen
                        ],
                    )
                else:
                    ans = result(
                        "unsupported",
                        None,
                        question="Supported questions include: "
                        + "; ".join(
                            g.get("utterances", [k])[0] for k, g in m["goals"].items()
                        )
                        + ".",
                    )
            ans = saveproof(p, a, d, ans, facts)
        else:
            base = {
                "model": b["model"],
                "goal": goal,
                "facts": facts,
                "case_id": cid,
                "mode": requested_mode,
            }
            ans = run(
                p,
                base,
                res,
                pinned=d,
                client_tools=names,
                call_tool=b.get("tool_choice", "auto") != "none",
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
        "expires": time.time() + 3600,
    }
    if not inv and requested_mode == "simulate":
        body["facts"] = state.get("facts", {}) if state else {}
        body["missing"] = state.get("missing", []) if state else []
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
    }
    tc = ans.get("tool_call")
    msg = {"role": "assistant", "content": None if tc else render(ans)}
    if tc:
        msg["tool_calls"] = [tc]
    reason = "tool_calls" if tc else "stop"
    base = {"id": "chatcmpl-" + ident(), "model": a["id"], "created": int(time.time())}
    if not b.get("stream"):
        return JSONResponse(
            {
                **base,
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
                        **base,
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
            content = msg["content"]
            for i in range(0, len(content), 32):
                yield event({"content": content[i : i + 32]})
        yield event({}, reason)
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)
