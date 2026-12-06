"""Deterministic Answer Composer & Output Realizer (Text / Markdown / JSON Schema).

Turns typed rule proofs and reranked OKF passages into natural, structured, grounded
answers — with zero runtime LLM calls and 100% citation backing.
"""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from .rank import content_tokens


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in (text or "").splitlines():
        p = re.sub(r"^[-*•]\s*", "", para).strip()
        if not p:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", p):
            s = sent.strip()
            if s:
                out.append(s)
    return out


def _select_sentences_mmr(
    query: str,
    candidates: list[tuple[str, str, float]],
    *,
    max_sentences: int = 3,
    already_seen: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Select the highest-relevance, non-redundant supporting sentences across passages."""
    q_toks = set(content_tokens(query))
    seen_norm = set(already_seen or set())
    scored: list[tuple[float, str, str, set[str]]] = []

    for sent, bid, base_bonus in candidates:
        norm = re.sub(r"\s+", " ", sent.lower()).strip(" .")
        if len(norm) < 12 or norm in seen_norm:
            continue
        stoks = set(content_tokens(sent))
        if not stoks:
            continue
        overlap = len(q_toks & stoks) / max(1, len(q_toks))
        # Mild boost for exception/condition clauses so caveats aren't dropped
        caveat_boost = (
            0.14
            if re.search(r"\b(?:unless|except|however|provided|extended|must|within|at most|at least)\b", sent, re.I)
            else 0.0
        )
        score = 0.55 * overlap + 0.35 * base_bonus + caveat_boost
        scored.append((score, sent, bid, stoks))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: list[tuple[str, str]] = []
    chosen_toks: list[set[str]] = []

    for _, sent, bid, stoks in scored:
        if len(chosen) >= max_sentences:
            break
        norm = re.sub(r"\s+", " ", sent.lower()).strip(" .")
        if norm in seen_norm:
            continue
        if any(
            (len(stoks & prev) / max(1, len(stoks | prev))) >= 0.72
            for prev in chosen_toks
        ):
            continue
        seen_norm.add(norm)
        chosen.append((sent, bid))
        chosen_toks.append(stoks)
    return chosen


def _fill_template(tpl: str, values: dict[str, Any]) -> str:
    def repl(m: re.Match[str]) -> str:
        k = m.group(1)
        if k in values and values[k] is not None:
            v = values[k]
            return ", ".join(map(str, v)) if isinstance(v, list) else str(v)
        return m.group(0)

    rendered = re.sub(r"\{([a-z0-9_]+)\}", repl, tpl)
    # Remove any unfilled placeholders gracefully
    if re.search(r"\{[a-z0-9_]+\}", rendered):
        return ""
    return rendered


def _format_citations(cites: list[str]) -> str:
    clean = list(dict.fromkeys(c for c in cites if c))
    return f"  [{', '.join(clean)}]" if clean else ""


def compose_decision(
    ans: dict[str, Any],
    *,
    facts: dict[str, Any] | None = None,
    templates: dict[str, str] | None = None,
    dialogue_act: str = "decision",
    style: str = "normal",
) -> dict[str, Any]:
    """Compose a natural, grounded answer frame for a typed rule or reference goal result."""
    status = ans.get("status", "needs_evidence")
    cites = list(dict.fromkeys(ans.get("citations") or []))
    prefix = "Hypothetical result. " if ans.get("hypothetical") else ""
    reasons: list[str] = []

    if status == "action_pending":
        text = "The operation is pending verification."
        return {"text": text, "frame": "action", "reasons": [], "citations": cites}

    if status == "action_completed":
        text = "Operation confirmed. " + json.dumps(ans.get("output"), sort_keys=True)
        return {"text": text, "frame": "action", "reasons": [], "citations": cites}

    if status == "answered":
        out = ans.get("output") or {}
        # Build base headline preserving exact domain phrasing & backward compatibility
        if isinstance(out, dict):
            if out.get("answer"):
                headline = str(out["answer"])
            elif out.get("description"):
                headline = str(out["description"])
            elif out.get("definition"):
                headline = str(out["definition"])
            elif out.get("required") and isinstance(out["required"], list):
                items = [str(x) for x in out["required"]]
                if style == "bullets" or dialogue_act == "list":
                    headline = "Required items:\n" + "\n".join(f"- {it}" for it in items)
                else:
                    headline = "Required: " + ", ".join(items)
            else:
                headline = ". ".join(
                    k.replace("_", " ").capitalize()
                    + ": "
                    + (", ".join(map(str, v)) if isinstance(v, list) else str(v))
                    for k, v in out.items()
                )
        else:
            headline = str(out)

        # Fill compiled explanation templates for any applied rules!
        tpl_map = templates or {}
        ctx_vals = {**(facts or {}), **(out if isinstance(out, dict) else {})}
        for step in ans.get("steps") or []:
            if step.get("type") == "rule":
                rid = step.get("rule_id")
                tpl = tpl_map.get(rid)
                if tpl:
                    filled = _fill_template(tpl, ctx_vals)
                    if filled and filled not in reasons:
                        reasons.append(filled)

        # Handle why_not alternative analysis
        alt_lines: list[str] = []
        for alt in ans.get("alternative") or []:
            if alt.get("missing"):
                alt_lines.append(
                    f"Rule `{alt['rule']}` could not be confirmed because `{alt['missing'].replace('_', ' ')}` is missing."
                )
            elif alt.get("condition_satisfied") is False:
                alt_lines.append(
                    f"Rule `{alt['rule']}` did not apply because its condition was not met."
                )

        body = prefix + headline
        if style != "concise" and reasons and not out.get("description") and not out.get("answer"):
            # Attach concise explanation without duplicating the headline
            reason_line = reasons[0]
            if reason_line.lower() not in body.lower():
                body = f"{body.rstrip('.')}. {reason_line}"
        if alt_lines:
            body = f"{body}\n\n" + " ".join(alt_lines)

        text = body + _format_citations(cites)
        return {
            "text": text,
            "frame": "decision",
            "reasons": reasons,
            "citations": cites,
        }

    # Non-answered statuses (clarify, needs_evidence, conflict, unsupported, invalid_facts, limit_reached)
    fallback_msgs = {
        "conflict": "The available records disagree. This case needs review.",
        "unsupported": "This question is outside the model’s supported goals.",
        "invalid_facts": "The supplied case facts are inconsistent.",
        "limit_reached": "The evaluation reached its resource limit.",
    }
    text = ans.get("question") or fallback_msgs.get(
        status, "Additional evidence is required."
    )
    if style != "concise":
        for option in ans.get("conditional_outcomes", []):
            field = option["field"].replace("_", " ")
            output = ", ".join(f"{k} = {v}" for k, v in option["output"].items())
            text += f"\nIf {field} = {json.dumps(option['value'])}, {output}."
            text += _format_citations(option["citations"])
    return {"text": text, "frame": status, "reasons": [], "citations": cites}


def compose_retrieval(
    query: str,
    passages: list[dict[str, Any]],
    *,
    dialogue_act: str = "lookup",
    answer_bank: dict[str, dict[str, Any]] | None = None,
    style: str = "normal",
    policy_lookup: bool = False,
) -> dict[str, Any]:
    """Compose a natural, LLM-like grounded response from reranked OKF passages."""
    if not passages:
        return {
            "text": "I couldn't find matching information in this model's compiled knowledge.",
            "frame": "unsupported",
            "reasons": [],
            "citations": [],
            "answer_parts": [],
        }

    if policy_lookup:
        # Keep the wording and conditions together. A change from "up to" to
        # "at least" changes a policy even when all the numbers are correct.
        cited = passages[:1] if style == "concise" else passages[:2]
        return {
            "text": "\n\n".join(
                str(p["text"]).strip() + _format_citations([p["id"]]) for p in cited
            ),
            "frame": "policy_evidence",
            "citations": [p["id"] for p in cited],
            "reasons": [],
        }

    bank = answer_bank or {}
    top = passages[0]
    top_bank = bank.get(top["id"]) or {}
    top_title = (top_bank.get("title") or top.get("title") or "").strip()
    top_short = (
        top_bank.get("short")
        or top.get("short_answer")
        or top.get("summary")
        or ""
    ).strip()
    top_summary = (top_bank.get("summary") or top.get("summary") or "").strip()
    top_steps = list(top_bank.get("steps") or top.get("steps") or [])

    used_cites: list[str] = [top["id"]]
    reasons: list[str] = []

    # 1. COMPARE frame -> Markdown table across distinct passages
    if dialogue_act == "compare" and len(passages) >= 2:
        rows = [
            "| Topic | Summary | Source |",
            "|---|---|---|",
        ]
        for p in passages[:4]:
            pb = bank.get(p["id"]) or {}
            t = (pb.get("title") or p.get("title") or p["id"]).replace("|", "/")
            s = (pb.get("short") or p.get("summary") or p.get("text", "")[:160]).replace(
                "|", "/"
            ).replace("\n", " ")
            rows.append(f"| {t} | {s} | `{p['id']}` |")
            if p["id"] not in used_cites:
                used_cites.append(p["id"])
        text = "\n".join(rows)
        return {
            "text": text,
            "frame": "compare",
            "reasons": [f"Compared {len(passages[:4])} matching knowledge sections."],
            "citations": used_cites,
        }

    # 2. PROCEDURE frame -> Numbered steps
    if dialogue_act == "procedure":
        steps = list(top_steps)
        if not steps:
            for p in passages[:2]:
                for line in str(p.get("text") or "").splitlines():
                    cleaned = re.sub(r"^(?:[-*•]|\d+\.)\s*", "", line).strip()
                    if cleaned and len(cleaned) >= 12 and cleaned != top_summary:
                        steps.append(cleaned)
                if p["id"] not in used_cites:
                    used_cites.append(p["id"])
        if steps:
            head = f"**{top_title}** — {top_short}" if top_title and top_short else (top_short or top_title)
            step_lines = [f"{i}. {st}" for i, st in enumerate(steps[:8], 1)]
            text = (f"{head}\n\n" if head else "") + "\n".join(step_lines) + _format_citations(used_cites)
            return {
                "text": text,
                "frame": "procedure",
                "reasons": [f"Extracted {len(step_lines)} grounded steps from {top_title or top['id']}."],
                "citations": used_cites,
            }

    # 3. LIST frame -> Bulleted requirements/items
    if dialogue_act == "list" or style == "bullets":
        bullets: list[str] = []
        if top_steps:
            bullets.extend(top_steps)
        else:
            # Look for explicit "requires ..." lists first
            m_req = re.search(r"requires\s+([^.]+)\.", str(top.get("text") or ""), re.I)
            if m_req:
                bullets.extend(
                    x.strip()
                    for x in re.split(r",|\band\b", m_req.group(1))
                    if x.strip()
                )
        if not bullets:
            cand_sents: list[tuple[str, str, float]] = []
            for p in passages[:3]:
                for s in _split_sentences(p.get("text") or p.get("summary") or ""):
                    cand_sents.append((s, p["id"], float(p.get("rerank_score", p.get("score", 0.5)))))
            for s, bid in _select_sentences_mmr(query, cand_sents, max_sentences=5):
                bullets.append(s)
                if bid not in used_cites:
                    used_cites.append(bid)
        if bullets:
            lead = f"**{top_title}**" if top_title else "Key points"
            text = f"{lead}:\n" + "\n".join(f"- {b}" for b in bullets[:6]) + _format_citations(used_cites)
            return {
                "text": text,
                "frame": "list",
                "reasons": [f"Compiled {len(bullets[:6])} grounded items."],
                "citations": used_cites,
            }

    # 4. DEFINITION frame -> Crisp definition lead + optional detail
    if dialogue_act == "definition":
        lead = top_short or top_summary or _split_sentences(top.get("text", ""))[0]
        if top_title and not lead.lower().startswith(top_title.lower()):
            lead = f"**{top_title}:** {lead}"
        if style == "concise":
            text = lead + _format_citations(used_cites)
        else:
            seen = {re.sub(r"\s+", " ", (top_short or top_summary).lower()).strip(" .")}
            cand_sents = [
                (s, top["id"], 0.9) for s in _split_sentences(top.get("text") or "")
            ]
            extras = _select_sentences_mmr(query, cand_sents, max_sentences=2, already_seen=seen)
            body = lead + (" " + " ".join(s for s, _ in extras) if extras else "")
            text = body + _format_citations(used_cites)
        return {
            "text": text,
            "frame": "definition",
            "reasons": [f"Defined from {top_title or top['id']}."],
            "citations": used_cites,
        }

    # 5. YES_NO frame -> Grounded polarity lead + exact condition/reason
    if dialogue_act == "yes_no":
        core = top_short or top_summary or _split_sentences(top.get("text", ""))[0]
        low_core = (core + " " + str(top.get("text") or "")).lower()
        if re.search(r"\b(?:prohibited|not allowed|cannot|may not|ineligible|excluded|never)\b", low_core):
            polarity = "No — "
        elif re.search(r"\b(?:only if|provided|unless|within|at most|at least|requires|if )\b", low_core):
            polarity = "It depends on the conditions — "
        elif re.search(r"\b(?:may|allowed|permitted|eligible|can|available|standard)\b", low_core):
            polarity = "Yes — "
        else:
            polarity = ""
        lead = polarity + core
        cand_sents: list[tuple[str, str, float]] = []
        for idx_p, p in enumerate(passages[:2]):
            bonus = 0.9 if idx_p == 0 else 0.6
            for s in _split_sentences(p.get("text") or ""):
                cand_sents.append((s, p["id"], bonus))
        seen = {re.sub(r"\s+", " ", core.lower()).strip(" .")}
        extras = (
            []
            if style == "concise"
            else _select_sentences_mmr(query, cand_sents, max_sentences=2, already_seen=seen)
        )
        for _, bid in extras:
            if bid not in used_cites:
                used_cites.append(bid)
        body = lead + (" " + " ".join(s for s, _ in extras) if extras else "")
        return {
            "text": body + _format_citations(used_cites),
            "frame": "yes_no",
            "reasons": [f"Grounded in {top_title or top['id']}."],
            "citations": used_cites,
        }

    # 6. LOOKUP / GENERAL KNOWLEDGE frame -> Direct answer first + focused MMR details
    direct = top_short or top_summary
    if not direct:
        top_sents = _split_sentences(top.get("text") or "")
        direct = top_sents[0] if top_sents else str(top.get("text") or "")

    if style == "concise":
        text = direct + _format_citations(used_cites)
        return {
            "text": text,
            "frame": "lookup",
            "reasons": [f"Top grounded section: {top_title or top['id']}."],
            "citations": used_cites,
        }

    seen_norm = {re.sub(r"\s+", " ", direct.lower()).strip(" .")}
    if top_summary:
        seen_norm.add(re.sub(r"\s+", " ", top_summary.lower()).strip(" ."))

    cand_sents = []
    max_passages = 3 if style == "detailed" else 2
    for idx_p, p in enumerate(passages[:max_passages]):
        p_score = float(p.get("rerank_score", p.get("score", 0.5)))
        weight = max(0.3, p_score) * (1.0 if idx_p == 0 else 0.78)
        for s in _split_sentences(p.get("text") or p.get("summary") or ""):
            cand_sents.append((s, p["id"], weight))

    max_extra = 4 if style == "detailed" else 2
    extras = _select_sentences_mmr(
        query, cand_sents, max_sentences=max_extra, already_seen=seen_norm
    )

    parts = [direct]
    if top_summary and top_summary != direct and style == "detailed":
        parts.append(top_summary)

    same_block_extras = [s for s, bid in extras if bid == top["id"]]
    other_block_extras = [(s, bid) for s, bid in extras if bid != top["id"]]

    if same_block_extras:
        parts.append(" ".join(same_block_extras))
    if other_block_extras:
        for s, bid in other_block_extras:
            if bid not in used_cites:
                used_cites.append(bid)
        related_text = " ".join(s for s, _ in other_block_extras)
        connector = (
            "Note: "
            if re.search(r"\b(?:unless|except|however|extended|fallback|outside)\b", related_text, re.I)
            else "Additionally, "
        )
        if connector == "Additionally, " and related_text and related_text[0].isupper():
            related_text = related_text[0].lower() + related_text[1:]
        parts.append(connector + related_text)

    body = "\n\n".join(parts)
    if top_title and top_title.lower() not in body.lower() and style != "concise":
        body = f"**{top_title}** — {body}"

    return {
        "text": body + _format_citations(used_cites),
        "frame": "lookup",
        "reasons": [f"Synthesized from {len(used_cites)} grounded section(s)."],
        "citations": used_cites,
    }


def compose_greeting(model: dict[str, Any]) -> dict[str, Any]:
    """Friendly, grounded capability intro when the user says hi/help."""
    prompts: list[str] = []
    for gid, g in (model.get("goals") or {}).items():
        if not g.get("auto_okf") and g.get("utterances"):
            prompts.append(g["utterances"][0])
    if len(prompts) < 3:
        for b in model.get("blocks") or []:
            for q in b.get("questions") or []:
                if q not in prompts:
                    prompts.append(q)
                    break
            if len(prompts) >= 3:
                break
    sample_block = (
        "\n".join(f"- {p}" for p in prompts[:3])
        if prompts
        else "- Ask about any policy, rule, definition, or procedure in my knowledge base."
    )
    text = (
        "Hello! I'm a deterministic Logical Knowledge Model compiled from this domain's verified OKF knowledge.\n\n"
        "You can ask me questions such as:\n"
        f"{sample_block}"
    )
    return {"text": text, "frame": "greeting", "reasons": [], "citations": []}


def compose_unsupported(
    model: dict[str, Any],
    nearest_passages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Honest out-of-scope / low-confidence abstention with closest supported topics."""
    suggestions: list[str] = []
    for p in (nearest_passages or [])[:3]:
        t = (p.get("title") or "").strip()
        qs = p.get("questions") or []
        if qs:
            suggestions.append(qs[0])
        elif t:
            suggestions.append(t)
    if not suggestions:
        for k, g in (model.get("goals") or {}).items():
            if not g.get("auto_okf"):
                suggestions.append((g.get("utterances") or [k.replace("_", " ")])[0])
            if len(suggestions) >= 3:
                break
    base = "That question is outside this model's compiled knowledge."
    if suggestions:
        base += " Topics I can answer include: " + "; ".join(suggestions[:3]) + "."
    return {"text": base, "frame": "unsupported", "reasons": [], "citations": []}


def validate_response_schema(value: Any, response_format: dict[str, Any]) -> None:
    wrapper = response_format.get("json_schema")
    schema = wrapper.get("schema") if isinstance(wrapper, dict) else None
    if not isinstance(schema, dict):
        raise ValueError("Provide an object schema in json_schema.schema")
    try:
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, registry=Registry()).validate(value)
    except (SchemaError, ValidationError, Unresolvable) as exc:
        raise ValueError(
            "The requested schema cannot represent this grounded result"
        ) from exc


def realize_json_output(
    frame: dict[str, Any],
    ans: dict[str, Any],
    *,
    nlu_info: dict[str, Any] | None = None,
    facts: dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Render deterministic structured JSON matching json_object or caller-supplied json_schema."""
    nlu = nlu_info or {}
    canonical_payload: dict[str, Any] = {
        "status": ans.get("status", "answered"),
        "goal": ans.get("goal"),
        "dialogue_act": nlu.get("dialogue_act", frame.get("frame", "lookup")),
        "answer": frame.get("text", ""),
        "output": ans.get("output"),
        "reasons": frame.get("reasons", []),
        "missing": ans.get("missing", []),
        "conditional_outcomes": ans.get("conditional_outcomes", []),
        "facts": {
            k: v for k, v in (facts or {}).items() if not str(k).startswith("__")
        },
        "citations": frame.get("citations", ans.get("citations", [])),
        "confidence": round(
            float(
                nlu.get("intent_confidence")
                or (
                    (ans.get("output") or {}).get("passages", [{}])[0].get("score", 0.0)
                    if isinstance(ans.get("output"), dict)
                    and (ans.get("output") or {}).get("passages")
                    else nlu.get("act_confidence", 0.85)
                )
            ),
            4,
        ),
        "trace_id": ans.get("trace_id"),
    }

    rf = response_format or {}
    if rf.get("type") == "json_schema":
        js = rf.get("json_schema") or {}
        schema = js.get("schema") if isinstance(js, dict) else None
        if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
            # Build lookup pool from canonical_payload + output + facts
            pool: dict[str, Any] = {**canonical_payload}
            if isinstance(ans.get("output"), dict):
                for ok, ov in ans["output"].items():
                    pool.setdefault(ok, ov)
            for fk, fv in (facts or {}).items():
                if not str(fk).startswith("__"):
                    pool.setdefault(fk, fv)
            pool_lower = {k.lower(): v for k, v in pool.items()}
            # Common semantic aliases for caller JSON schemas
            aliases = {
                "response": pool["answer"],
                "text": pool["answer"],
                "summary": pool["answer"],
                "message": pool["answer"],
                "result": (
                    ans["output"].get("result")
                    if isinstance(ans.get("output"), dict) and "result" in ans["output"]
                    else pool["answer"]
                ),
                "sources": pool["citations"],
                "evidence": pool["citations"],
                "intent": pool["goal"] or pool["dialogue_act"],
                "explanation": " ".join(pool["reasons"]) or pool["answer"],
            }
            mapped: dict[str, Any] = {}
            for prop_name, prop_schema in schema["properties"].items():
                if prop_name in pool:
                    raw_val = pool[prop_name]
                elif prop_name.lower() in pool_lower:
                    raw_val = pool_lower[prop_name.lower()]
                elif prop_name.lower() in aliases:
                    raw_val = aliases[prop_name.lower()]
                else:
                    if prop_name not in schema.get("required", []):
                        continue
                    raw_val = None
                mapped[prop_name] = raw_val
            validate_response_schema(mapped, rf)
            return json.dumps(mapped, ensure_ascii=False, sort_keys=True)

    if rf.get("type") == "json_schema":
        validate_response_schema(canonical_payload, rf)
    return json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True)


def stream_chunks(content: str, words_per_chunk: int = 4) -> list[str]:
    """Split text into natural word-boundary chunks for smooth LLM-like SSE streaming."""
    if not content:
        return []
    tokens = re.findall(r"\S+\s*|\s+", content)
    chunks: list[str] = []
    for i in range(0, len(tokens), words_per_chunk):
        chunks.append("".join(tokens[i : i + words_per_chunk]))
    return chunks
