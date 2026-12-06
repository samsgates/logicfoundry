"""Standalone zero-DB, zero-LLM CPU inference server for any exported .lkm model file.

Launch via:
    python -m logicfoundry.manage serve path/to/model.lkm --port 8095
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from .artifact import retrieve, unpack_bundle
from .compose import (
    compose_decision,
    compose_greeting,
    compose_retrieval,
    compose_unsupported,
    realize_json_output,
    stream_chunks,
)
from .contracts import ChatRequest, Evaluate, Retrieve
from .domains import (
    escalation_frame,
    escalation_result,
    get_profile,
    merged_aliases,
    threshold_for,
    with_disclaimer,
)
from .engine import active_evidence, evaluate, result
from .nlu import understand
from .rank import DEFAULT_ANSWERABILITY_THRESHOLD
from .runtime import _ensure_v2_extras, _extract_presentation, _match_why_not
from .storage import sha
from .thinking import (
    ENGINE as THINKING_ENGINE,
    hybrid_nlu_assist,
    hybrid_retrieve_with_expansion,
    hybrid_synthesize,
    thinking_mode,
    thinking_model_name,
)


def create_standalone_app(
    lkm_path: str | Path,
    *,
    model_name: str | None = None,
    verify_signature: bool = True,
) -> FastAPI:
    path = Path(lkm_path).resolve()
    raw = path.read_bytes()
    digest = sha(raw)
    model, db, extras = unpack_bundle(raw, verify_signature=verify_signature)
    if model.get("domain"):
        model["aliases"] = merged_aliases(model)
    extras = _ensure_v2_extras(model, extras)
    profile = get_profile(model.get("domain"))
    name = model_name or path.stem

    app = FastAPI(title=f"LogicFoundry Standalone LKM ({name})", version="2.0.0")
    sessions: dict[str, dict[str, Any]] = {}

    @app.get("/health/live")
    def live():
        return {
            "status": "live",
            "model": name,
            "digest": digest,
            "runtime": "standalone-cpu",
            "thinking": {
                "model": thinking_model_name(),
                "mode": thinking_mode(),
                "live": THINKING_ENGINE.is_available(),
            },
        }

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": int(path.stat().st_mtime),
                    "owned_by": "logicfoundry",
                }
            ],
        }

    @app.get("/lkm/v1/models/{mname}/capabilities")
    def capabilities(mname: str):
        return {
            "model": name,
            "digest": digest,
            "format": extras.get("format", "lkm/2.0"),
            "intelligence": "lkm-v2",
            "goals": [k for k, g in model["goals"].items() if not g.get("auto_okf")],
            "language": "en",
            "response_formats": ["text", "json_object", "json_schema"],
            "stream": True,
        }

    @app.post("/lkm/v1/evaluate")
    def eval_endpoint(b: Evaluate):
        return evaluate(
            model,
            b.goal,
            b.facts or {},
            as_of=b.as_of,
        )

    @app.post("/lkm/v1/retrieve")
    def retrieve_endpoint(b: Retrieve):
        try:
            allowed = active_evidence(model["blocks"], b.as_of)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid policy date") from exc
        return {
            "digest": digest,
            "passages": retrieve(
                model,
                db,
                b.query,
                allowed,
                b.limit,
                concept_type=b.concept_type,
                tags=b.tags,
                tfidf_index=extras.get("tfidf"),
                reranker=extras.get("reranker"),
                graph=extras.get("graph"),
                questions_by_block=extras.get("questions_by_block"),
            ),
        }

    @app.post("/v1/chat/completions")
    def chat_endpoint(req_body: ChatRequest):
        b = req_body.model_dump(exclude_unset=True)
        messages = b["messages"]
        style, sys_json = _extract_presentation(messages)
        rf = b.get("response_format")
        if sys_json and rf is None:
            rf = {"type": "json_object"}
        last = messages[-1]
        if last.get("role") != "user" or not isinstance(last.get("content"), str):
            raise HTTPException(status_code=400, detail="Expected user message")
        q = last["content"][:12000]
        slm_q = profile.redact_text(q)
        escalation = profile.check_escalation(q)
        effective_thinking = b.get("thinking") or thinking_mode()
        slm_json_fulfilled = False
        nlu_info = understand(
            model, q, nlu_data=extras.get("nlu"), messages=messages
        )
        nlu_info, _ = hybrid_nlu_assist(
            model, slm_q, nlu_info, effort="off" if escalation else effective_thinking
        )
        goal = nlu_info["goal"]
        facts = dict(nlu_info["facts"])
        dialogue_act = nlu_info["dialogue_act"]

        if escalation:
            frame = escalation_frame(escalation)
            ans = escalation_result(escalation, profile)
        elif nlu_info["route"] == "greeting":
            frame = compose_greeting(model)
            ans = result("answered", "greeting", output={"answer": frame["text"]})
        elif nlu_info["route"] == "clarify_goal" and nlu_info["alternatives"]:
            ans = result(
                "clarify",
                None,
                question="Which goal did you mean: " + ", ".join(nlu_info["alternatives"]) + "?",
            )
            frame = compose_decision(ans, style=style)
        elif not goal:
            reranker = extras.get("reranker") or {}
            passages, _ = hybrid_retrieve_with_expansion(
                model,
                db,
                nlu_info["effective_query"],
                active_evidence(model["blocks"]),
                extras,
                dialogue_act=dialogue_act,
                k=5,
                effort=effective_thinking,
                slm_hint_query=nlu_info.get("slm_search_query"),
            )
            threshold = threshold_for(
                profile, float(reranker.get("threshold", DEFAULT_ANSWERABILITY_THRESHOLD))
            )
            top_score = passages[0]["score"] if passages else 0.0
            top_feats = passages[0].get("features", {}) if passages else {}
            has_signal = bool(passages) and (
                top_score >= threshold
                and (
                    top_feats.get("coverage", 0.0) >= 0.18
                    or top_feats.get("tfidf_cos", 0.0) >= 0.14
                    or top_feats.get("question_sim", 0.0) >= 0.20
                )
            )
            if has_signal and dialogue_act != "out_of_scope":
                chosen = [x for x in passages if x["score"] >= top_score * 0.55][:4]
                frame = compose_retrieval(
                    nlu_info["effective_query"],
                    chosen,
                    dialogue_act=dialogue_act,
                    answer_bank=extras.get("answers"),
                    policy_lookup=nlu_info.get("policy_lookup", False),
                    style=style,
                )
                frame, synth_meta = hybrid_synthesize(
                    slm_q,
                    frame,
                    passages=chosen,
                    dialogue_act=dialogue_act,
                    style=style,
                    effort=effective_thinking,
                    response_format=rf,
                    cache_key_prefix=digest,
                    is_decision_goal=False,
                )
                slm_json_fulfilled = bool(synth_meta.get("slm_json_fulfilled"))
                ans = result(
                    "answered",
                    "knowledge_retrieval",
                    output={"answer": frame["text"]},
                    citations=frame["citations"],
                )
            else:
                frame = compose_unsupported(model, passages[:3])
                ans = result("unsupported", None, question=frame["text"])
        else:
            ans = evaluate(model, goal, facts)
            frame = compose_decision(
                ans,
                facts=facts,
                templates=extras.get("templates"),
                dialogue_act=dialogue_act,
                style=style,
            )
            if ans.get("status") == "answered":
                cited_blocks = [
                    blk
                    for blk in model.get("blocks") or []
                    if blk["id"] in set(ans.get("citations") or [])
                ]
                frame, synth_meta = hybrid_synthesize(
                    slm_q,
                    frame,
                    passages=cited_blocks,
                    decision=ans.get("output") if isinstance(ans.get("output"), dict) else None,
                    facts=facts,
                    dialogue_act=dialogue_act,
                    style=style,
                    effort=effective_thinking,
                    response_format=rf,
                    cache_key_prefix=digest,
                    is_decision_goal=True,
                )
                slm_json_fulfilled = bool(synth_meta.get("slm_json_fulfilled"))

        if slm_json_fulfilled:
            content = frame["text"]
        elif rf and rf.get("type") in ("json_object", "json_schema"):
            try:
                content = realize_json_output(
                    frame, ans, nlu_info=nlu_info, facts=facts, response_format=rf
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            content = with_disclaimer(frame["text"], profile, ans.get("status"), ans.get("goal"))

        base_resp = {
            "id": "chatcmpl-" + str(uuid.uuid4()),
            "model": name,
            "created": int(time.time()),
        }
        if not b.get("stream"):
            return JSONResponse(
                {
                    **base_resp,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
                headers={"X-LKM-Model-Digest": digest},
            )

        def gen():
            def ev(delta, end=None):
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

            yield ev({"role": "assistant"})
            for chunk in stream_chunks(content):
                yield ev({"content": chunk})
            yield ev({}, "stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"X-LKM-Model-Digest": digest},
        )

    return app
