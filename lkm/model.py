"""Load an exported ``.lkm`` file and query it in-process.

Everything here runs the same engine code as the LogicFoundry platform
(``logicfoundry.engine``, ``nlu``, ``rank``, ``compose``, ``thinking``): the
library adds loading, trust configuration and a small Python API on top.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from logicfoundry.artifact import retrieve as _retrieve
from logicfoundry.artifact import unpack_bundle
from logicfoundry.common import sha
from logicfoundry.compose import (
    compose_decision,
    compose_greeting,
    compose_retrieval,
    compose_unsupported,
    realize_json_output,
)
from logicfoundry.domains import (
    escalation_frame,
    escalation_result,
    get_profile,
    merged_aliases,
    threshold_for,
    with_disclaimer,
)
from logicfoundry.engine import Invalid, active_evidence, evaluate, result
from logicfoundry.nlu import understand
from logicfoundry.rank import DEFAULT_ANSWERABILITY_THRESHOLD
from logicfoundry.serving import ensure_v2_extras, extract_presentation, run_suite
from logicfoundry.thinking import (
    ThinkingEngine,
    hybrid_nlu_assist,
    hybrid_retrieve_with_expansion,
    hybrid_synthesize,
)

from .llm import LLM, THINKING_MODES

MAX_QUESTION_CHARS = 12000
_OFF_ENGINE = ThinkingEngine(mode="off")


class LKMError(ValueError):
    """The request cannot be answered as sent (bad message list, bad schema...)."""


class SignatureRequired(LKMError):
    """A signed file was loaded without a trusted public key."""


class AuthorityError(LKMError):
    """A fact was supplied directly that the model only accepts from a stronger source."""


@dataclass
class Answer:
    """What the model said and why.

    ``text`` is the reply (a JSON string when a JSON response format was asked).
    ``status`` is ``answered``, ``clarify``, ``missing``, ``unsupported``,
    ``conflict`` or ``escalated``. ``citations`` are source block IDs.
    ``llm`` records whether the paired model wrote the text and whether the
    Fidelity Gate accepted it.
    """

    text: str
    status: str
    goal: str | None = None
    citations: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    output: Any = None
    route: str | None = None
    dialogue_act: str | None = None
    llm: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return self.text


def _message_text(content: Any) -> str | None:
    """OpenAI content may be a string or a list of parts; keep the text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text")
        ]
        return "\n".join(x for x in parts if x) if parts else None
    return None


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise LKMError("Each message needs a role")
        text = _message_text(m.get("content"))
        out.append({**m, "content": text if text is not None else m.get("content")})
    return out


def _resolve_public_key(public_key: Any) -> Any:
    if public_key is not None:
        return public_key
    for var in ("LKM_PUBLIC_KEY", "LF_PUBLIC_KEY"):
        if os.getenv(var):
            return os.environ[var]
    return None


class LKM:
    """A loaded Logical Knowledge Model.

        model = LKM.load("loans.lkm", public_key="MCowBQYDK2VwAyEA...")
        model.evaluate("loan_eligible", {"days": 10, "staff": True})
        model.ask("How long can staff borrow a laptop?").text
    """

    def __init__(
        self,
        model: dict[str, Any],
        index_db: bytes,
        extras: dict[str, Any],
        *,
        name: str,
        digest: str,
        path: Path | None = None,
        signature_verified: bool = True,
    ) -> None:
        if model.get("domain"):
            model["aliases"] = merged_aliases(model)
        self.model = model
        self.index_db = index_db
        self.extras = ensure_v2_extras(model, extras)
        self.name = name
        self.digest = digest
        self.path = path
        self.signature_verified = signature_verified
        self.profile = get_profile(model.get("domain"))

    # -- loading ----------------------------------------------------------
    @classmethod
    def load(
        cls,
        source: str | Path | bytes,
        *,
        name: str | None = None,
        public_key: Any = None,
        verify: bool = True,
    ) -> "LKM":
        """Load a ``.lkm`` file (path or bytes).

        The file's Ed25519 signature is checked against ``public_key`` (raw
        base64, PEM, a path to either, or the ``LKM_PUBLIC_KEY`` environment
        variable). Member hashes are always checked. ``verify=False`` skips only
        the signature check; use it for local experiments, never in production.
        """
        if isinstance(source, (bytes, bytearray)):
            raw, path = bytes(source), None
        else:
            path = Path(source).expanduser().resolve()
            raw = path.read_bytes()
        key = _resolve_public_key(public_key)
        if verify and key is None:
            raise SignatureRequired(
                "This .lkm file is signed. Pass public_key=... (or set LKM_PUBLIC_KEY) with "
                "the key from Ship > Operations > Use outside LogicFoundry, or pass "
                "verify=False to skip the signature check."
            )
        model, db, extras = unpack_bundle(raw, verify_signature=verify, public_key=key)
        return cls(
            model,
            db,
            extras,
            name=name or (path.stem if path else "lkm"),
            digest=sha(raw),
            path=path,
            signature_verified=verify,
        )

    # -- metadata ---------------------------------------------------------
    @property
    def format(self) -> str:
        return self.extras.get("format", "lkm/2.0")

    @property
    def goals(self) -> dict[str, dict[str, Any]]:
        return {k: g for k, g in self.model["goals"].items() if not g.get("auto_okf")}

    @property
    def fields(self) -> dict[str, dict[str, Any]]:
        return self.model["fields"]

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "digest": self.digest,
            "format": self.format,
            "domain": self.model.get("domain", "general"),
            "signature_verified": self.signature_verified,
            "goals": {
                gid: {
                    "kind": g.get("kind", "decision"),
                    "examples": (g.get("utterances") or [])[:3],
                }
                for gid, g in self.goals.items()
            },
            "fields": {
                k: {kk: v[kk] for kk in ("type", "values", "min", "max", "unit") if kk in v}
                for k, v in self.fields.items()
            },
            "rules": len(self.model.get("rules") or []),
            "knowledge_blocks": len(self.model.get("blocks") or []),
            "examples": len(self.model.get("examples") or []),
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "digest": self.digest,
            "format": self.format,
            "intelligence": "lkm-v2",
            "goals": list(self.goals),
            "language": "en",
            "response_formats": ["text", "json_object", "json_schema"],
            "stream": True,
        }

    def self_test(self) -> dict[str, Any]:
        """Re-run the decision examples packed with the model. ``qualified`` means all passed."""
        cases = self.model.get("examples") or (self.extras.get("auto_tests") or {}).get(
            "functional"
        ) or []
        if not cases:
            return {"passed": 0, "total": 0, "qualified": True, "goals": {}, "cases": []}
        return run_suite(self.model, cases)

    # -- input authority ------------------------------------------------------
    def _derived_only(self, key: str) -> bool:
        spec = self.model["fields"].get(key, {})
        return "derive" in spec and not spec.get("self_reported")

    def _connector_only(self, key: str) -> bool:
        return self.model["fields"].get(key, {}).get("authority") == "connector"

    # -- deterministic APIs -------------------------------------------------
    def evaluate(
        self,
        goal: str,
        facts: dict[str, Any] | None = None,
        *,
        as_of: str | None = None,
        mode: str = "inspect",
    ) -> dict[str, Any]:
        """Run the typed rule engine for one goal. Returns status, output, citations, missing and steps.

        As on the platform, a derived field (such as ``elapsed_days`` computed
        from two dates) cannot be supplied directly: pass its source facts and
        the engine derives it. ``mode="simulate"`` lifts that check for what-if
        analysis. Connector-backed fields are accepted here, because the calling
        system takes the connector's place outside the platform.
        """
        if mode not in ("inspect", "simulate"):
            raise LKMError("mode must be 'inspect' or 'simulate'")
        facts = facts or {}
        if mode != "simulate":
            blocked = sorted(k for k in facts if self._derived_only(k))
            if blocked:
                raise AuthorityError(
                    "Input requires stronger authority: "
                    + ", ".join(blocked)
                    + " is derived; supply its source facts instead"
                )
        return evaluate(self.model, goal, facts, as_of=as_of)

    def retrieve(
        self,
        query: str,
        *,
        limit: int = 8,
        as_of: str | None = None,
        concept_type: str | None = None,
        tags: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Ranked knowledge passages for a query (hybrid TF-IDF + learned reranker)."""
        try:
            allowed = active_evidence(self.model["blocks"], as_of)
        except ValueError as exc:
            raise LKMError("Invalid policy date") from exc
        return _retrieve(
            self.model,
            self.index_db,
            query,
            allowed,
            limit,
            concept_type=concept_type,
            tags=tags,
            tfidf_index=self.extras.get("tfidf"),
            reranker=self.extras.get("reranker"),
            graph=self.extras.get("graph"),
            questions_by_block=self.extras.get("questions_by_block"),
        )

    # -- conversational API ---------------------------------------------------
    def ask(self, question: str, **kw: Any) -> Answer:
        """Answer one question. Keyword arguments are the same as :meth:`chat`."""
        return self.chat([{"role": "user", "content": question}], **kw)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        llm: LLM | None = None,
        thinking: str | None = None,
        response_format: dict[str, Any] | None = None,
        style: str | None = None,
        strict_system: bool = False,
    ) -> Answer:
        """Answer the last user message of an OpenAI-style conversation.

        ``llm`` pairs a small language model (see :mod:`lkm.llm`); without one
        the answer is fully deterministic. ``thinking`` overrides the LLM's
        default effort for this call. ``style`` is ``normal``, ``concise``,
        ``detailed`` or ``bullets`` (system messages such as "Be concise" set it
        too). ``response_format`` follows the OpenAI shape
        (``{"type": "json_object"}`` or ``{"type": "json_schema", ...}``).
        """
        messages = normalize_messages(messages)
        if not messages:
            raise LKMError("Expected at least one message")
        try:
            sys_style, sys_json = extract_presentation(messages, strict=strict_system)
        except ValueError as exc:
            raise LKMError(str(exc)) from exc
        style = style or sys_style
        rf = response_format
        if sys_json and rf is None:
            rf = {"type": "json_object"}
        last = messages[-1]
        if last.get("role") != "user" or not isinstance(last.get("content"), str):
            raise LKMError("Expected user message")
        if thinking is not None and thinking not in THINKING_MODES:
            raise LKMError(f"thinking must be one of {THINKING_MODES}")

        engine = llm.engine if llm is not None else _OFF_ENGINE
        effort = "off" if llm is None else (thinking or engine.mode)

        model, extras, profile = self.model, self.extras, self.profile
        q = last["content"][:MAX_QUESTION_CHARS]
        slm_q = profile.redact_text(q)
        escalation = profile.check_escalation(q)
        slm_json_fulfilled = False
        synth_meta: dict[str, Any] = {}
        nlu_info = understand(model, q, nlu_data=extras.get("nlu"), messages=messages)
        nlu_info, nlu_meta = hybrid_nlu_assist(
            model, slm_q, nlu_info, effort="off" if escalation else effort, engine=engine
        )
        goal = nlu_info["goal"]
        # Chat text is the weakest source: like the platform runtime, never let
        # it set a derived value or a connector-verified fact directly. The
        # engine derives the former from source facts or asks for them.
        facts = {
            k: v
            for k, v in nlu_info["facts"].items()
            if not (self._derived_only(k) or self._connector_only(k))
        }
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
                self.index_db,
                nlu_info["effective_query"],
                active_evidence(model["blocks"]),
                extras,
                dialogue_act=dialogue_act,
                k=5,
                effort=effort,
                slm_hint_query=nlu_info.get("slm_search_query"),
                engine=engine,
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
                    effort=effort,
                    response_format=rf,
                    cache_key_prefix=self.digest,
                    is_decision_goal=False,
                    engine=engine,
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
                cited = set(ans.get("citations") or [])
                cited_blocks = [blk for blk in model.get("blocks") or [] if blk["id"] in cited]
                frame, synth_meta = hybrid_synthesize(
                    slm_q,
                    frame,
                    passages=cited_blocks,
                    decision=ans.get("output") if isinstance(ans.get("output"), dict) else None,
                    facts=facts,
                    dialogue_act=dialogue_act,
                    style=style,
                    effort=effort,
                    response_format=rf,
                    cache_key_prefix=self.digest,
                    is_decision_goal=True,
                    engine=engine,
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
                raise LKMError(str(exc)) from exc
        else:
            content = with_disclaimer(frame["text"], profile, ans.get("status"), ans.get("goal"))

        llm_meta = {
            "paired": llm is not None,
            "model": engine.model_name if llm is not None else None,
            "thinking": effort,
            "understanding_used": bool(nlu_meta.get("used")),
            "synthesis_used": bool(synth_meta.get("used")),
            "fidelity_verified": synth_meta.get("fidelity_verified"),
            "skipped_reason": synth_meta.get("skipped_reason"),
            "violations": synth_meta.get("violations") or [],
        }
        return Answer(
            text=content,
            status=ans.get("status", "answered"),
            goal=ans.get("goal"),
            citations=list(frame.get("citations") or ans.get("citations") or []),
            facts={k: v for k, v in facts.items() if not str(k).startswith("__")},
            missing=list(ans.get("missing") or []),
            output=ans.get("output"),
            route=nlu_info.get("route"),
            dialogue_act=dialogue_act,
            llm=llm_meta,
        )

    def __repr__(self) -> str:
        return f"LKM(name={self.name!r}, format={self.format!r}, goals={list(self.goals)!r})"


def load(source: str | Path | bytes, **kw: Any) -> LKM:
    """Shortcut for :meth:`LKM.load`."""
    return LKM.load(source, **kw)


def dumps(answer: Answer) -> str:
    return json.dumps(answer.to_dict(), ensure_ascii=False, indent=2, default=str)


__all__ = ["LKM", "Answer", "LKMError", "SignatureRequired", "AuthorityError", "Invalid", "load", "dumps"]
