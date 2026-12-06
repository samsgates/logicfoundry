"""Simple Open Knowledge Format (OKF) compiler (DeepSeek at build time) and parser.

DeepSeek is ONLY used offline during source ingestion/conversion to normalize raw
documents into clean, structured OKF Markdown. Compiled .lkm artifacts execute and
retrieve 100% deterministically on CPU with zero LLM calls at runtime.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from .documents import candidates as regex_candidates, slug
from .engine import Invalid

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
MAX_SOURCE_CHARS = 48000

SYSTEM_PROMPT = """You are a Knowledge Compiler for LogicFoundry (Logical Knowledge Models).
Convert the provided raw source document into a single, clean Open Knowledge Format (OKF) Markdown document optimized for deterministic CPU retrieval and rule extraction.

STRICT OUTPUT RULES:
1. Output ONLY raw Markdown starting with YAML frontmatter `---` and ending after the final section. Do NOT wrap output in ```markdown fences or add commentary.
2. Required YAML frontmatter fields:
   - type: one of policy, concept, procedure, faq, reference, guide
   - title: concise document title
   - description: one-sentence summary of what this document covers
   - tags: list of 3-10 lowercase retrieval keywords/topics
   - aliases: optional YAML key-value mapping of user phrasing/synonyms to canonical domain term (e.g. `normal queue: standard intake`)
   - sources: list containing the original source filename
3. Organize the body into clear, self-contained `## Section Title` blocks (one concept, policy clause, procedure, or topic per `##` section). Use `###` only for sub-topics when needed.
4. Inside EVERY `##` section, follow this simple, predictable structure:
   - **Summary:** One or two crisp sentences directly answering or stating the core rule/fact.
   - **Keywords:** Comma-separated searchable terms, synonyms, and identifiers for this section.
   - **Details:** Grounded facts, numbers, dates, thresholds, conditions, exceptions, and steps copied faithfully from the source. NEVER invent facts, numbers, or policies not present in the source.
   - **Questions:** 2-4 natural questions a user would ask that this section answers (as bullet points `- ...`).
5. Preserve exact domain logic! Whenever the source defines a term, requirement, or conditional threshold rule, include a clear canonical line in Details:
   - Definitions: `<Term> means <definition>.`
   - Requirements/checklists: `<Topic> requires <item 1>, <item 2> and <item 3>.`
   - Threshold/routing rules: `For <goal_name>, if <field> <is at most|is at least|is below|is above|equals|is> <value>, return <outcome>.`
   - Notice-window clauses (if present): preserve the exact original phrasing for base window, verified extension, and fallback.
6. Keep every number, date, unit, identifier, and exception exact and lossless."""


def deepseek_enabled() -> bool:
    return bool(os.getenv("DEEPSEEK_API_KEY", "").strip()) and os.getenv(
        "LF_OKF_LLM", "1"
    ).strip().lower() not in ("0", "false", "off", "no")


def is_okf_markdown(name: str, data: bytes) -> bool:
    """Return True if uploaded bytes are already a Markdown file with valid OKF frontmatter."""
    if Path(name).suffix.lower() != ".md" or b"\0" in data:
        return False
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return False
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return False
    try:
        end = lines.index("---", 1)
    except ValueError:
        return False
    if end > 200:
        return False
    try:
        front = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError:
        return False
    return isinstance(front, dict) and isinstance(front.get("type"), str) and bool(front["type"].strip())


def _strip_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:markdown|md|yaml)?\s*\n(.*?)\n```\s*$", s, re.S | re.I)
    return m.group(1).strip() if m else s


def _split_frontmatter(md_text: str) -> tuple[dict[str, Any], str, int]:
    lines = md_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise Invalid("OKF document must start with YAML frontmatter (---)")
    try:
        end = lines.index("---", 1)
    except ValueError as e:
        raise Invalid("Unterminated OKF YAML frontmatter") from e
    if end > 200:
        raise Invalid("OKF frontmatter exceeds 200-line limit")
    front = yaml.safe_load("\n".join(lines[1:end])) or {}
    if not isinstance(front, dict) or not isinstance(front.get("type"), str) or not front["type"].strip():
        raise Invalid("OKF frontmatter requires a string 'type' field")
    body = "\n".join(lines[end + 1 :])
    return front, body, end + 2


def _clean_tags(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[,;]+", raw)
    elif isinstance(raw, list):
        items = [str(x) for x in raw]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        t = " ".join(item.strip().strip("`*_").split()).lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _clean_aliases(raw: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                out[ks] = vs
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                for k, v in item.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs:
                        out[ks] = vs
            elif isinstance(item, str):
                parts = re.split(r"\s*(?:->|=>|→|:)\s*", item.strip(), maxsplit=1)
                if len(parts) == 2 and parts[0] and parts[1]:
                    out[parts[0].strip()] = parts[1].strip()
    return out


def _parse_section_fields(section_text: str) -> dict[str, Any]:
    """Extract structured OKF sub-fields (Summary, Keywords, Details, Questions) from a section."""
    summary_parts: list[str] = []
    keywords: list[str] = []
    questions: list[str] = []
    detail_lines: list[str] = []
    in_questions = False
    in_details = False

    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_sum = re.match(r"^(?:[-*]\s*)?\*\*Summary:\*\*\s*(.+)$", line, re.I)
        if m_sum:
            in_questions = False
            in_details = False
            summary_parts.append(m_sum.group(1).strip())
            continue
        m_kw = re.match(r"^(?:[-*]\s*)?\*\*Keywords?:\*\*\s*(.+)$", line, re.I)
        if m_kw:
            in_questions = False
            in_details = False
            keywords.extend(_clean_tags(m_kw.group(1)))
            continue
        m_det = re.match(r"^(?:[-*]\s*)?\*\*Details?:\*\*\s*(.*)$", line, re.I)
        if m_det:
            in_questions = False
            in_details = True
            if m_det.group(1).strip():
                detail_lines.append(m_det.group(1).strip())
            continue
        m_q = re.match(r"^(?:[-*]\s*)?\*\*Questions?:\*\*\s*(.*)$", line, re.I)
        if m_q:
            in_questions = True
            in_details = False
            if m_q.group(1).strip():
                questions.append(m_q.group(1).strip())
            continue
        if in_questions and re.match(r"^[-*•]\s+", line):
            q = re.sub(r"^[-*•]\s+", "", line).strip()
            if q:
                questions.append(q)
            continue
        if re.match(r"^(?:[-*]\s*)?\*\*[A-Za-z ]+:\*\*", line):
            in_questions = False
            in_details = False
        if in_details or not in_questions:
            detail_lines.append(line)

    return {
        "summary": " ".join(summary_parts).strip(),
        "keywords": list(dict.fromkeys(keywords)),
        "questions": list(dict.fromkeys(questions)),
        "details": "\n".join(detail_lines).strip(),
    }


def parse_okf(md_text: str, source_name: str = "") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse an OKF Markdown document into normalized frontmatter metadata and concept blocks."""
    front, body, body_start_line = _split_frontmatter(md_text)
    doc_type = front["type"].strip()
    doc_title = str(front.get("title") or Path(source_name).stem or "Knowledge document").strip()
    doc_desc = str(front.get("description") or "").strip()
    doc_tags = _clean_tags(front.get("tags"))
    doc_aliases = _clean_aliases(front.get("aliases"))
    doc_sources = (
        [str(x).strip() for x in front.get("sources", []) if str(x).strip()]
        if isinstance(front.get("sources"), list)
        else ([source_name] if source_name else [])
    )
    meta = {
        "type": doc_type,
        "title": doc_title,
        "description": doc_desc,
        "tags": doc_tags,
        "aliases": doc_aliases,
        "sources": doc_sources,
    }
    if "generated" in front:
        meta["generated"] = front["generated"]

    # Partition body into heading-scoped concept blocks.
    sections: list[dict[str, Any]] = []
    heading_stack: list[str] = []
    current_lines: list[str] = []
    current_title = doc_title
    current_path: list[str] = [doc_title]
    current_start = body_start_line
    fenced = False

    def flush(end_line: int) -> None:
        raw_section = "\n".join(current_lines).strip()
        if not raw_section:
            return
        parsed = _parse_section_fields(raw_section)
        merged_tags = list(dict.fromkeys([*doc_tags, *parsed["keywords"]]))
        idx = len(sections) + 1
        summary = parsed["summary"]
        details = parsed["details"]
        # Clean readable block text: prefer Summary + Details when structured, else raw section.
        if summary and details:
            clean_text = f"{summary}\n{details}"
        elif summary:
            clean_text = summary
        else:
            clean_text = raw_section
        links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", raw_section)
        blk: dict[str, Any] = {
            "id": f"okf-{idx}",
            "title": current_title,
            "doc_title": doc_title,
            "concept_type": doc_type,
            "summary": summary or (doc_desc if idx == 1 else ""),
            "tags": merged_tags,
            "questions": parsed["questions"],
            "text": clean_text.strip(),
            "locator": {
                "format": "okf",
                "section": current_path[:],
                "line": current_start,
                "end_line": max(current_start, end_line),
                **({"source_name": source_name} if source_name else {}),
            },
            "disposition": "unreviewed",
            "kind": "concept",
        }
        if links:
            blk["links"] = links
        sections.append(blk)

    body_lines = body.splitlines()
    for offset, line in enumerate(body_lines):
        lineno = body_start_line + offset
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            current_lines.append(line)
            continue
        if not fenced and stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            heading_text = stripped[level:].strip()
            if heading_text:
                flush(lineno - 1)
                if level == 1:
                    heading_stack = [heading_text]
                else:
                    # Keep H2/H3 hierarchy cleanly nested
                    depth = max(0, level - 2)
                    heading_stack = heading_stack[:depth] + [heading_text]
                current_title = heading_text
                current_path = heading_stack[:]
                current_lines = []
                current_start = lineno
                continue
        current_lines.append(line)
    flush(body_start_line + max(0, len(body_lines) - 1))

    if not sections:
        raise Invalid("OKF document contains no concept sections")
    return meta, sections


def _chunk_source_text(raw_blocks: list[dict[str, Any]], max_chars: int = MAX_SOURCE_CHARS) -> str:
    parts: list[str] = []
    total = 0
    for b in raw_blocks:
        txt = str(b.get("text", "")).strip()
        if not txt:
            continue
        loc = b.get("locator") or {}
        tag = f"[{b.get('id', '')}]"
        if "page" in loc:
            tag = f"[p.{loc['page']}]"
        elif "section" in loc and loc["section"]:
            tag = f"[{' > '.join(loc['section'])}]"
        entry = f"{tag} {txt}"
        if total + len(entry) + 2 > max_chars:
            parts.append("...[truncated for length]...")
            break
        parts.append(entry)
        total += len(entry) + 2
    return "\n\n".join(parts)


def convert_to_okf(
    name: str,
    raw_blocks: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Use DeepSeek Chat API (build-time only) to compile raw blocks into structured OKF Markdown."""
    key = (api_key or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if not key:
        raise Invalid("DEEPSEEK_API_KEY is not configured")
    used_model = (model or os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL)).strip() or DEFAULT_MODEL
    endpoint = (
        (base_url or os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        + "/chat/completions"
    )
    source_text = _chunk_source_text(raw_blocks)
    if not source_text.strip():
        raise Invalid("Source contains no text to convert to OKF")

    user_prompt = (
        f"Source filename: {name}\n\n"
        "Convert the following source content into a clean, lossless OKF Markdown document:\n\n"
        f"{source_text}"
    )
    payload = {
        "model": used_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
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
            timeout=120.0,
        )
        res.raise_for_status()
        body = res.json()
        content = body["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:240]
        raise RuntimeError(f"DeepSeek API error ({e.response.status_code}): {detail}") from e
    except Exception as e:
        raise RuntimeError(f"DeepSeek OKF conversion failed: {e}") from e

    okf_md = _strip_fences(content)
    # Inject provenance metadata into frontmatter if DeepSeek omitted `generated` or `sources`
    meta, okf_blocks = parse_okf(okf_md, source_name=name)
    if "generated" not in meta:
        meta["generated"] = {
            "by": f"deepseek:{used_model}",
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    return {
        "okf_markdown": okf_md,
        "meta": meta,
        "blocks": okf_blocks,
        "provider": "deepseek",
        "model": used_model,
    }


def okf_candidates(
    meta: dict[str, Any],
    okf_blocks: list[dict[str, Any]],
    raw_blocks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Derive typed LKM candidates (goals, fields, rules, aliases, issues) from OKF blocks."""
    # 1. Run sentence-level deterministic recognizers inside every OKF block while preserving OKF block IDs.
    pseudo_lines: list[dict[str, Any]] = []
    for b in okf_blocks:
        for line in b["text"].splitlines():
            cleaned = re.sub(r"^[-*•]\s*", "", line).strip()
            if cleaned:
                pseudo_lines.append({"id": b["id"], "text": cleaned, "kind": "clause"})
    derived = regex_candidates(pseudo_lines)

    goals: dict[str, Any] = dict(derived["goals"])
    fields: dict[str, Any] = dict(derived["fields"])
    rules: list[dict[str, Any]] = list(derived["rules"])
    issues: list[dict[str, Any]] = list(derived["issues"])
    aliases: dict[str, str] = dict(meta.get("aliases", {}))

    # Deduplicate rule IDs if multiple rules came from the same OKF block.
    seen_rule_ids: set[str] = set()
    for r in rules:
        base_id = r["rule_id"]
        rid = base_id
        n = 2
        while rid in seen_rule_ids:
            rid = f"{base_id}_{n}"
            n += 1
        r["rule_id"] = rid
        seen_rule_ids.add(rid)

    # 2. If raw_blocks had deterministic rules/goals not already matched in OKF, map them to the best OKF block.
    if raw_blocks and okf_blocks:
        raw_cands = regex_candidates(raw_blocks)
        fallback_block_id = okf_blocks[0]["id"]
        for r in raw_cands["rules"]:
            if not any(
                existing["goal"] == r["goal"] and existing["when"] == r["when"]
                for existing in rules
            ):
                rid = r["rule_id"]
                n = 2
                while rid in seen_rule_ids:
                    rid = f"{r['rule_id']}_{n}"
                    n += 1
                seen_rule_ids.add(rid)
                rules.append({**r, "rule_id": rid, "evidence_ids": [fallback_block_id]})
        for fk, fv in raw_cands["fields"].items():
            fields.setdefault(fk, fv)
        for gk, gv in raw_cands["goals"].items():
            if gk not in goals:
                gcopy = dict(gv)
                if "evidence" in gcopy:
                    gcopy["evidence"] = [fallback_block_id]
                goals[gk] = gcopy

    # 3. Promote OKF sections that carry explicit Questions + Summary into reference goals.
    for b in okf_blocks:
        questions = b.get("questions") or []
        summary = (b.get("summary") or "").strip()
        title = (b.get("title") or "").strip()
        if not (questions and summary):
            continue
        gid = "okf_" + (slug(title) or slug(b["id"]) or "concept")
        base_gid = gid
        n = 2
        while gid in goals:
            gid = f"{base_gid}_{n}"
            n += 1
        utterances = list(dict.fromkeys([*questions, title])) if title else list(questions)
        goals[gid] = {
            "kind": "reference",
            "utterances": utterances[:8],
            "answer": {
                "title": title or b.get("doc_title", ""),
                "description": summary,
            },
            "evidence": [b["id"]],
        }

    return {
        "goals": goals,
        "fields": fields,
        "rules": rules,
        "issues": issues,
        "aliases": aliases,
    }
