"""Build-time Knowledge Compiler & Teacher enrichment pass.

Compiles OKF blocks, rules, goals and fields into structured CPU-ready artifacts:
- Concept graph (related links, heading proximity, shared tags, rule families)
- doc2query synthetic question bank per section
- Goal paraphrases & slot/enum synonym maps
- Precompiled Answer Bank & AST-derived rule explanation templates
- Automatic functional + retrieval + intent evaluation test suite

DeepSeek may optionally enrich paraphrases, synthetic questions, synonyms and
explanation templates at build time (cached deterministically). Runtime NEVER calls
any LLM.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from .engine import evaluate, refs

TEACHER_PROMPT_VERSION = "teacher-v1.0"

TEACHER_SYSTEM_PROMPT = """You are a Teacher Compiler for LogicFoundry (CPU-native Logical Knowledge Models).
Given a model's compiled OKF sections, goals, fields and rules, produce synthetic training data in strict JSON format so the CPU runtime can understand natural user language, retrieve accurately, and explain results clearly — with ZERO LLM calls at runtime.

Return ONLY a valid JSON object matching this exact schema:
{
  "goal_paraphrases": {
    "<goal_id>": ["8 to 12 diverse natural phrasings a user might type: formal, casual, short, indirect"]
  },
  "section_questions": {
    "<block_id>": ["3 to 6 realistic user questions answered by this section, using varied phrasing"]
  },
  "field_synonyms": {
    "<field_name>": ["natural English phrases referring to this field"]
  },
  "enum_synonyms": {
    "<field_name>": {"<enum_value>": ["synonyms or paraphrases"]}
  },
  "rule_explanations": {
    "<rule_id>": "One crisp, natural English sentence explaining why this rule fires. You may ONLY use {field_name} placeholders that exist in the rule's fields."
  },
  "heldout_eval": [
    {"query": "natural paraphrased test question", "expected_block": "<block_id>", "expected_goal": null}
  ]
}

STRICT RULES:
1. Only reference goal_ids, block_ids, field_names, enum values, and rule_ids that exist in the provided input.
2. NEVER invent policy facts, numbers, dates, or exceptions not in the input.
3. Keep paraphrases genuinely varied (avoid trivial rewordings)."""


def _human_field(name: str) -> str:
    return name.replace("_", " ").strip()


def ast_to_english(node: dict[str, Any], fields: dict[str, Any]) -> str:
    """Deterministically render a rule AST condition into readable English with {field} placeholders."""
    op = node.get("op", "")
    if op == "ref":
        key = node["path"].removeprefix("case.")
        return f"{_human_field(key)} ({{{key}}})"
    if op == "literal":
        val = node.get("value")
        unit = node.get("unit") or node.get("currency") or ""
        if isinstance(val, bool):
            return "true" if val else "false"
        return f"{val} {unit}".strip()
    args = node.get("args") or []
    if op == "not" and len(args) == 1:
        a = args[0]
        if a.get("op") == "ref":
            key = a["path"].removeprefix("case.")
            return f"{_human_field(key)} is not verified"
        return f"not ({ast_to_english(a, fields)})"
    if op == "and":
        parts = [ast_to_english(a, fields) for a in args]
        return " and ".join(parts)
    if op == "or":
        parts = [ast_to_english(a, fields) for a in args]
        return " or ".join(parts)
    cmp_words = {
        "lte": "is at most",
        "lt": "is below",
        "gte": "is at least",
        "gt": "is above",
        "eq": "equals",
        "ne": "does not equal",
        "in": "is in",
    }
    if op in cmp_words and len(args) == 2:
        left = ast_to_english(args[0], fields)
        right = ast_to_english(args[1], fields)
        return f"{left} {cmp_words[op]} {right}"
    if op == "relation":
        name = _human_field(node.get("name", "relation"))
        rendered_args = ", ".join(ast_to_english(a, fields) for a in args)
        return f"{name} holds for ({rendered_args})"
    if op == "days" and len(args) == 2:
        return f"days between {ast_to_english(args[0], fields)} and {ast_to_english(args[1], fields)}"
    return op


def _build_default_rule_template(
    rule: dict[str, Any], fields: dict[str, Any]
) -> str:
    cond_text = ast_to_english(rule["when"], fields)
    out = rule.get("then") or {}
    out_parts = [
        f"{_human_field(k)} is {', '.join(map(str, v)) if isinstance(v, list) else v}"
        for k, v in out.items()
    ]
    outcome_text = "; ".join(out_parts) if out_parts else "the rule applies"
    return f"Because {cond_text}, {outcome_text}."


def _build_concept_graph(model: dict[str, Any]) -> dict[str, Any]:
    blocks = model.get("blocks", [])
    nodes: list[dict[str, Any]] = []
    slug_to_ids: dict[str, list[str]] = {}
    section_groups: dict[tuple[str, str], list[str]] = {}
    tag_groups: dict[str, list[str]] = {}

    for b in blocks:
        bid = b["id"]
        bslug = (b.get("slug") or "").lower()
        nodes.append(
            {
                "id": bid,
                "slug": bslug,
                "title": b.get("title") or b.get("doc_title") or bid,
                "kind": b.get("kind") or "concept",
                "concept_type": b.get("concept_type") or "",
                "tags": list(b.get("tags") or []),
                "source": b.get("source") or "",
            }
        )
        if bslug:
            slug_to_ids.setdefault(bslug, []).append(bid)
        loc_sec = b.get("locator", {}).get("section") or []
        if isinstance(loc_sec, list) and loc_sec:
            section_groups.setdefault((b.get("source") or "", str(loc_sec[0])), []).append(bid)
        for t in b.get("tags") or []:
            tl = str(t).strip().lower()
            if len(tl) > 2:
                tag_groups.setdefault(tl, []).append(bid)

    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(src: str, dst: str, etype: str) -> None:
        if src == dst or not src or not dst:
            return
        key = (src, dst, etype)
        if key not in seen_edges:
            seen_edges.add(key)
            edges.append({"from": src, "to": dst, "type": etype})

    # 1. Explicit OKF Related links
    for b in blocks:
        for rel in b.get("related") or []:
            for target_id in slug_to_ids.get(str(rel).lower(), []):
                add_edge(b["id"], target_id, "related")
                add_edge(target_id, b["id"], "related")

    # 2. Same top-level heading/section context
    for bids in section_groups.values():
        if 2 <= len(bids) <= 12:
            for i in range(len(bids) - 1):
                add_edge(bids[i], bids[i + 1], "adjacent_section")
                add_edge(bids[i + 1], bids[i], "adjacent_section")

    # 3. Shared domain tags (>= 2 tags in common)
    pair_counts: dict[tuple[str, str], int] = {}
    for bids in tag_groups.values():
        if len(bids) > 25:
            continue
        for i in range(len(bids)):
            for j in range(i + 1, len(bids)):
                pair = (bids[i], bids[j])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
    for (a, b), cnt in pair_counts.items():
        if cnt >= 2:
            add_edge(a, b, "shared_topic")
            add_edge(b, a, "shared_topic")

    # 4. Rule family dependencies (ensures base + exception + fallback clauses link!)
    by_goal: dict[str, set[str]] = {}
    for r in model.get("rules", []):
        for eid in r.get("evidence_ids") or []:
            by_goal.setdefault(r["goal"], set()).add(eid)
    for eids in by_goal.values():
        ordered = sorted(eids)
        if 2 <= len(ordered) <= 12:
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    add_edge(ordered[i], ordered[j], "rule_family")
                    add_edge(ordered[j], ordered[i], "rule_family")

    # 5. Entities from model/OKF + field enums
    entities_by_id: dict[str, dict[str, Any]] = {}
    for ent in model.get("entities") or []:
        eid = ent.get("id")
        if eid:
            entities_by_id[eid] = {
                "id": eid,
                "type": ent.get("type", "entity"),
                "names": list(dict.fromkeys(ent.get("names") or [eid])),
                "block_ids": [],
            }
    for fname, fspec in (model.get("fields") or {}).items():
        if fspec.get("type") == "enum":
            for val in fspec.get("values") or []:
                eid = re.sub(r"[^a-z0-9]+", "_", str(val).lower()).strip("_")
                if eid and eid not in entities_by_id:
                    entities_by_id[eid] = {
                        "id": eid,
                        "type": fname,
                        "names": [str(val), str(val).replace("_", " ")],
                        "block_ids": [],
                    }
    # Link entities to blocks where any entity name appears
    for ent in entities_by_id.values():
        pats = [
            re.compile(r"\b" + re.escape(n.lower()) + r"\b")
            for n in ent["names"]
            if len(n) >= 2
        ]
        matched: list[str] = []
        for b in blocks:
            hay = " ".join(
                [b.get("title", ""), b.get("summary", ""), b.get("text", "")]
            ).lower()
            if any(p.search(hay) for p in pats):
                matched.append(b["id"])
        ent["block_ids"] = matched

    return {
        "nodes": nodes,
        "edges": edges,
        "entities": list(entities_by_id.values()),
    }


def _build_synthetic_questions(model: dict[str, Any]) -> dict[str, list[str]]:
    """Generate doc2query questions for every block deterministically."""
    out: dict[str, list[str]] = {}
    goals_by_block: dict[str, list[str]] = {}
    for g in (model.get("goals") or {}).values():
        for eid in g.get("evidence") or []:
            goals_by_block.setdefault(eid, []).extend(g.get("utterances") or [])
    for r in model.get("rules") or []:
        g = (model.get("goals") or {}).get(r["goal"], {})
        for eid in r.get("evidence_ids") or []:
            goals_by_block.setdefault(eid, []).extend(g.get("utterances") or [])

    for b in model.get("blocks", []):
        bid = b["id"]
        qs: list[str] = []
        qs.extend(b.get("questions") or [])
        qs.extend(goals_by_block.get(bid) or [])
        title = (b.get("title") or "").strip()
        kind = (b.get("kind") or "concept").lower()
        if title and title != bid:
            qs.append(f"What is {title}?")
            if kind == "procedure":
                qs.append(f"How do I complete {title}?")
                qs.append(f"What are the steps for {title}?")
            elif kind == "rule":
                qs.append(f"What are the rules for {title}?")
                qs.append(f"How does {title} work?")
            elif kind == "definition":
                qs.append(f"Define {title}")
                qs.append(f"What does {title} mean?")
            else:
                qs.append(f"Tell me about {title}")
        tags = [str(t) for t in (b.get("tags") or []) if len(str(t)) > 2]
        if tags:
            qs.append(" ".join(tags[:4]))
        dedup = list(dict.fromkeys(q.strip() for q in qs if q and q.strip()))
        out[bid] = dedup[:16]
    return out


def _build_answer_bank(model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    bank: dict[str, dict[str, Any]] = {}
    for b in model.get("blocks", []):
        bid = b["id"]
        summary = (b.get("summary") or "").strip()
        text = (b.get("text") or "").strip()
        first_sent = re.split(r"(?<=[.!?])\s+", summary or text)[0].strip() if (summary or text) else ""
        short = (b.get("short_answer") or summary or first_sent)[:260].strip()
        bank[bid] = {
            "block_id": bid,
            "title": b.get("title") or b.get("doc_title") or bid,
            "kind": b.get("kind") or "concept",
            "concept_type": b.get("concept_type") or "",
            "short": short,
            "summary": summary or first_sent,
            "full": text or summary,
            "steps": list(b.get("steps") or []),
            "tags": list(b.get("tags") or []),
            "citations": [bid],
        }
    return bank


def _build_intent_samples(model: dict[str, Any]) -> dict[str, list[str]]:
    aliases = model.get("aliases") or {}
    samples: dict[str, list[str]] = {}
    for gid, g in (model.get("goals") or {}).items():
        phrases: list[str] = []
        clean_name = gid.replace("_", " ").strip()
        if not g.get("auto_okf"):
            phrases.append(clean_name)
        for u in g.get("utterances") or []:
            if isinstance(u, str) and u.strip():
                phrases.append(u.strip())
                # Generate alias-swapped variations
                ul = u.lower()
                for alias, target in aliases.items():
                    if target.lower() in ul:
                        swapped = re.sub(
                            re.escape(target), alias, u, flags=re.I
                        )
                        if swapped != u:
                            phrases.append(swapped)
        if g.get("kind", "decision") == "decision":
            phrases.extend(
                [
                    f"evaluate {clean_name}",
                    f"check {clean_name}",
                    f"determine {clean_name}",
                ]
            )
            # Also include referenced field names as weak cues
            used_fields = sorted(
                {
                    k
                    for r in model.get("rules") or []
                    if r["goal"] == gid
                    for k in refs(r["when"])
                }
            )
            if used_fields:
                phrases.append(
                    f"{clean_name} " + " ".join(f.replace("_", " ") for f in used_fields[:3])
                )
        samples[gid] = list(dict.fromkeys(p for p in phrases if p))
    return samples


def _build_slot_synonyms(model: dict[str, Any]) -> dict[str, Any]:
    field_syns: dict[str, list[str]] = {}
    enum_syns: dict[str, dict[str, list[str]]] = {}
    for fname, fspec in (model.get("fields") or {}).items():
        syns = [fname, fname.replace("_", " "), *(fspec.get("aliases") or [])]
        if fspec.get("unit"):
            syns.append(str(fspec["unit"]))
        field_syns[fname] = list(dict.fromkeys(s.strip().lower() for s in syns if str(s).strip()))
        if fspec.get("type") == "enum":
            enum_syns[fname] = {
                str(v): list(
                    dict.fromkeys([str(v).lower(), str(v).replace("_", " ").lower()])
                )
                for v in (fspec.get("values") or [])
            }
    return {"fields": field_syns, "enums": enum_syns}


def _extract_thresholds(node: dict[str, Any]) -> dict[str, set[Any]]:
    out: dict[str, set[Any]] = {}
    op = node.get("op")
    args = node.get("args") or []
    if op in ("lt", "lte", "gt", "gte", "eq", "ne") and len(args) == 2:
        if args[0].get("op") == "ref" and args[1].get("op") == "literal":
            k = args[0]["path"].removeprefix("case.")
            out.setdefault(k, set()).add(args[1]["value"])
        elif args[1].get("op") == "ref" and args[0].get("op") == "literal":
            k = args[1]["path"].removeprefix("case.")
            out.setdefault(k, set()).add(args[0]["value"])
    for a in args:
        sub = _extract_thresholds(a)
        for k, vals in sub.items():
            out.setdefault(k, set()).update(vals)
    return out


def _generate_auto_tests(
    model: dict[str, Any],
    questions_by_block: dict[str, list[str]],
    intent_samples: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic functional boundary tests, retrieval tests, and intent tests."""
    functional: list[dict[str, Any]] = []
    fields = model.get("fields") or {}
    rules_by_goal: dict[str, list[dict[str, Any]]] = {}
    for r in model.get("rules") or []:
        rules_by_goal.setdefault(r["goal"], []).append(r)

    for gid, g in (model.get("goals") or {}).items():
        if g.get("kind") == "reference":
            if not g.get("auto_okf"):
                functional.append(
                    {
                        "goal": gid,
                        "facts": {},
                        "status": "answered",
                        "output": g.get("answer"),
                        "citations": list(g.get("evidence") or []),
                    }
                )
            continue
        rs = rules_by_goal.get(gid) or []
        if not rs:
            continue
        used_keys = sorted({k for r in rs for k in refs(r["when"])})
        thresholds: dict[str, set[Any]] = {}
        for r in rs:
            for k, vals in _extract_thresholds(r["when"]).items():
                thresholds.setdefault(k, set()).update(vals)

        choices: dict[str, list[Any]] = {}
        for k in used_keys:
            fspec = fields.get(k, {})
            ftyp = fspec.get("type")
            if ftyp == "boolean":
                choices[k] = [False, True]
            elif ftyp == "enum":
                choices[k] = list(fspec.get("values") or [])[:4]
            elif ftyp == "integer":
                cand = set()
                for v in thresholds.get(k, set()):
                    if isinstance(v, int):
                        cand.update([v - 1, v, v + 1])
                if not cand:
                    cand = {0, 1, 10}
                mn = fspec.get("min")
                choices[k] = sorted(v for v in cand if mn is None or v >= mn)[:5]
            elif ftyp == "string":
                cand_s = [str(v) for v in thresholds.get(k, set())][:3]
                choices[k] = cand_s or ["sample"]
            else:
                choices[k] = []
        if not choices or any(not v for v in choices.values()):
            continue
        # Bounded cartesian product up to 12 boundary cases per goal
        added = 0
        for combo in itertools.product(*(choices[k] for k in used_keys)):
            if added >= 12:
                break
            facts = dict(zip(used_keys, combo))
            res = evaluate(model, gid, facts)
            if res["status"] == "answered" and res.get("output") is not None:
                functional.append(
                    {
                        "goal": gid,
                        "facts": facts,
                        "status": "answered",
                        "output": res["output"],
                        "citations": res["citations"],
                    }
                )
                added += 1

    retrieval_tests: list[dict[str, Any]] = []
    for b in model.get("blocks", []):
        bid = b["id"]
        qs = questions_by_block.get(bid) or []
        for q in qs[:3]:
            retrieval_tests.append(
                {
                    "query": q,
                    "expected_block": bid,
                    "expected_title": b.get("title") or bid,
                }
            )

    intent_tests: list[dict[str, Any]] = []
    for gid, g in (model.get("goals") or {}).items():
        if g.get("auto_okf"):
            continue
        for utt in (intent_samples.get(gid) or [])[:4]:
            intent_tests.append({"query": utt, "expected_goal": gid})

    return {
        "functional": functional[:40],
        "retrieval": retrieval_tests[:60],
        "intent": intent_tests[:40],
    }


def _enrich_with_deepseek(
    model: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    api_key: str | None = None,
    llm_model: str | None = None,
    base_url: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Optional DeepSeek build-time teacher pass (cached deterministically)."""
    # Imported lazily: okf pulls in the document stack (PyMuPDF, python-docx, YAML),
    # which the standalone ``lkm`` runtime does not install.
    from .okf import _strip_fences, deepseek_config

    key, used_model, endpoint = deepseek_config(
        api_key=api_key, model=llm_model, base_url=base_url
    )
    if not key:
        return None, "offline"

    # Compact representation of the model for teacher prompt
    compact = {
        "goals": {
            gid: {
                "kind": g.get("kind", "decision"),
                "utterances": g.get("utterances", [])[:6],
            }
            for gid, g in (model.get("goals") or {}).items()
            if not g.get("auto_okf")
        },
        "fields": {
            k: {
                "type": v.get("type"),
                **({"values": v["values"]} if v.get("values") else {}),
                **({"aliases": v["aliases"]} if v.get("aliases") else {}),
            }
            for k, v in (model.get("fields") or {}).items()
        },
        "rules": [
            {
                "rule_id": r["rule_id"],
                "goal": r["goal"],
                "when": r["when"],
                "then": r["then"],
            }
            for r in (model.get("rules") or [])[:30]
        ],
        "sections": [
            {
                "block_id": b["id"],
                "title": b.get("title") or b["id"],
                "kind": b.get("kind", "concept"),
                "summary": (b.get("summary") or b.get("text", ""))[:320],
                "tags": (b.get("tags") or [])[:8],
            }
            for b in (model.get("blocks") or [])[:40]
        ],
    }

    digest = hashlib.sha256(
        (
            json.dumps(compact, sort_keys=True, ensure_ascii=False)
            + "|"
            + TEACHER_PROMPT_VERSION
            + "|"
            + used_model
        ).encode("utf-8")
    ).hexdigest()

    cpath = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = cache_dir / f"teacher-{digest}.json"
        if cpath.exists():
            try:
                return json.loads(cpath.read_text(encoding="utf-8")), "cached"
            except Exception:
                pass

    payload = {
        "model": used_model,
        "temperature": 0.2,
        "max_tokens": 6000,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Generate strict JSON teacher enrichment data for this LKM:\n\n"
                    + json.dumps(compact, ensure_ascii=False)
                ),
            },
        ],
    }

    try:
        res = httpx.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=90.0,
        )
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"]
        parsed = json.loads(_strip_fences(content or ""))
        if not isinstance(parsed, dict):
            return None, "fallback"
        if cpath:
            try:
                cpath.write_text(
                    json.dumps(parsed, ensure_ascii=False, sort_keys=True),
                    encoding="utf-8",
                )
            except Exception:
                pass
        return parsed, f"deepseek:{used_model}"
    except Exception:
        return None, "fallback"


def _deepseek_enabled() -> bool:
    from .okf import deepseek_enabled

    return deepseek_enabled()


def compile_knowledge(
    model: dict[str, Any],
    *,
    use_deepseek: bool = False,
    cache_dir: Path | None = None,
    existing_rule_templates: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compile a model draft into full LKM v2 intelligence structures (CPU + optional build-time teacher)."""
    graph = _build_concept_graph(model)
    questions_by_block = _build_synthetic_questions(model)
    answer_bank = _build_answer_bank(model)
    intent_samples = _build_intent_samples(model)
    slot_synonyms = _build_slot_synonyms(model)

    fields = model.get("fields") or {}
    rule_templates: dict[str, str] = {}
    for r in model.get("rules") or []:
        rid = r["rule_id"]
        if existing_rule_templates and rid in existing_rule_templates:
            rule_templates[rid] = existing_rule_templates[rid]
        else:
            rule_templates[rid] = _build_default_rule_template(r, fields)

    teacher_status = "deterministic"
    heldout_eval: list[dict[str, Any]] = []

    if use_deepseek and _deepseek_enabled() and (model.get("blocks") or model.get("goals")):
        enriched, status = _enrich_with_deepseek(model, cache_dir=cache_dir)
        teacher_status = status
        if enriched:
            valid_goals = set((model.get("goals") or {}).keys())
            valid_blocks = {b["id"] for b in model.get("blocks") or []}
            valid_fields = set(fields.keys())
            valid_rules = {r["rule_id"]: r for r in model.get("rules") or []}

            for gid, phrases in (enriched.get("goal_paraphrases") or {}).items():
                if gid in valid_goals and isinstance(phrases, list):
                    merged = [
                        *(intent_samples.get(gid) or []),
                        *(str(p).strip() for p in phrases if isinstance(p, str) and p.strip()),
                    ]
                    intent_samples[gid] = list(dict.fromkeys(merged))[:24]

            for bid, qs in (enriched.get("section_questions") or {}).items():
                if bid in valid_blocks and isinstance(qs, list):
                    merged = [
                        *(questions_by_block.get(bid) or []),
                        *(str(q).strip() for q in qs if isinstance(q, str) and q.strip()),
                    ]
                    questions_by_block[bid] = list(dict.fromkeys(merged))[:20]

            for fname, syns in (enriched.get("field_synonyms") or {}).items():
                if fname in valid_fields and isinstance(syns, list):
                    merged = [
                        *(slot_synonyms["fields"].get(fname) or []),
                        *(str(s).strip().lower() for s in syns if isinstance(s, str) and s.strip()),
                    ]
                    slot_synonyms["fields"][fname] = list(dict.fromkeys(merged))[:16]

            for fname, mapping in (enriched.get("enum_synonyms") or {}).items():
                if fname in slot_synonyms["enums"] and isinstance(mapping, dict):
                    for ev, syns in mapping.items():
                        if ev in slot_synonyms["enums"][fname] and isinstance(syns, list):
                            merged = [
                                *slot_synonyms["enums"][fname][ev],
                                *(
                                    str(s).strip().lower()
                                    for s in syns
                                    if isinstance(s, str) and s.strip()
                                ),
                            ]
                            slot_synonyms["enums"][fname][ev] = list(dict.fromkeys(merged))[:12]

            for rid, tpl in (enriched.get("rule_explanations") or {}).items():
                if rid in valid_rules and isinstance(tpl, str) and tpl.strip():
                    # Verify every {placeholder} is a valid field or output key!
                    allowed_keys = valid_fields | set(valid_rules[rid].get("then", {}).keys())
                    placeholders = set(re.findall(r"\{([a-z0-9_]+)\}", tpl))
                    if placeholders <= allowed_keys:
                        rule_templates[rid] = tpl.strip()

            for item in enriched.get("heldout_eval") or []:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("query"), str)
                    and item["query"].strip()
                    and (
                        item.get("expected_block") in valid_blocks
                        or item.get("expected_goal") in valid_goals
                    )
                ):
                    heldout_eval.append(
                        {
                            "query": item["query"].strip(),
                            "expected_block": item.get("expected_block")
                            if item.get("expected_block") in valid_blocks
                            else None,
                            "expected_goal": item.get("expected_goal")
                            if item.get("expected_goal") in valid_goals
                            else None,
                        }
                    )

    auto_tests = _generate_auto_tests(model, questions_by_block, intent_samples)
    if heldout_eval:
        auto_tests["heldout"] = heldout_eval[:30]

    total_questions = sum(len(qs) for qs in questions_by_block.values())
    return {
        "teacher_status": teacher_status,
        "graph": graph,
        "questions_by_block": questions_by_block,
        "intent_samples": intent_samples,
        "slot_synonyms": slot_synonyms,
        "answers": answer_bank,
        "rule_templates": rule_templates,
        "auto_tests": auto_tests,
        "stats": {
            "concepts": len(model.get("blocks") or []),
            "rules": len(model.get("rules") or []),
            "goals": len(
                [g for g in (model.get("goals") or {}).values() if not g.get("auto_okf")]
            ),
            "fields": len(fields),
            "entities": len(graph["entities"]),
            "edges": len(graph["edges"]),
            "questions": total_questions,
            "auto_tests": sum(len(v) for v in auto_tests.values()),
        },
    }
