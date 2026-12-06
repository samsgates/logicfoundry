"""Inference helpers shared by the managed runtime and the standalone ``lkm`` library.

This module stays free of database, auth and web-framework imports so the
pip-installable ``lkm`` runtime can use it on any host.
"""

from __future__ import annotations

from typing import Any

from .engine import evaluate
from .nlu import _build_domain_vocab, train_nlu
from .rank import build_tfidf_index, train_reranker
from .teacher import compile_knowledge

ALLOWED_SYSTEM_HINTS = {
    "be concise",
    "answer in english",
    "use citations",
    "be detailed",
    "use bullet points",
    "respond in json",
}


class PresentationError(ValueError):
    """A system message asked for something other than a supported presentation hint."""


def ensure_v2_extras(model: dict[str, Any], extras: dict[str, Any] | None) -> dict[str, Any]:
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


def extract_presentation(
    messages: list[dict[str, Any]], *, strict: bool = True
) -> tuple[str, bool]:
    """Read presentation hints from system messages.

    An LKM answers only from its verified knowledge, so a system message cannot
    change what it says, only how it is presented. With ``strict`` (the managed
    runtime) any other system text is rejected; without it (the standalone
    library, where generic OpenAI clients send their own system prompts) other
    text is ignored.
    """
    style = "normal"
    want_json = False
    for x in messages:
        if x.get("role") != "system":
            continue
        hint = str(x.get("content", "")).lower().strip(". ")
        if hint not in ALLOWED_SYSTEM_HINTS:
            if strict:
                raise PresentationError("Unsupported presentation instruction")
            continue
        if hint == "be concise":
            style = "concise"
        elif hint == "be detailed":
            style = "detailed"
        elif hint == "use bullet points":
            style = "bullets"
        elif hint == "respond in json":
            want_json = True
    return style, want_json


def run_suite(model, cases):
    """Run decision test cases (the model's examples or compiled functional tests)."""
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
