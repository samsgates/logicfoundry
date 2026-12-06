"""Open Knowledge Format (OKF v2) compiler (DeepSeek at build time), verifier and parser.

DeepSeek is ONLY used offline during source ingestion/compilation to normalize raw
documents into clean, structured, verified OKF v2 (JSON source of truth + canonical
Markdown view). Compiled .lkm artifacts execute and retrieve 100% deterministically on
CPU with zero LLM calls at runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from .documents import candidates as regex_candidates, lit, op, ref, slug
from .engine import Invalid, typecheck

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
MAX_SOURCE_CHARS = 48000
CHUNK_CHAR_LIMIT = 14000
OKF_PROMPT_VERSION = "okf-v2.0"

VALID_DOC_TYPES = {"policy", "concept", "procedure", "faq", "reference", "guide"}
VALID_SECTION_KINDS = {
    "rule",
    "definition",
    "fact",
    "procedure",
    "faq",
    "table",
    "concept",
}
VALID_CONDITION_OPS = {"lte", "lt", "gte", "gt", "eq", "ne"}

WORD_NUMBERS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90",
    "hundred": "100",
}

OKF_JSON_SYSTEM_PROMPT = """You are a Knowledge Compiler for LogicFoundry (Logical Knowledge Models).
Convert the provided source document chunk into a strict, lossless Open Knowledge Format (OKF v2) JSON object optimized for deterministic CPU retrieval, reasoning, and answer composition.

STRICT JSON OUTPUT RULES:
1. Return ONLY a valid JSON object matching this schema (no markdown fences, no commentary):
{
  "type": "policy | concept | procedure | faq | reference | guide",
  "title": "concise document title",
  "description": "one-sentence summary of what this document covers",
  "tags": ["3-10 lowercase retrieval keywords/topics"],
  "aliases": {"user phrasing or synonym": "canonical domain term"},
  "entities": [{"id": "slug", "type": "entity_type", "names": ["canonical", "synonym"]}],
  "sections": [
    {
      "slug": "stable-kebab-or-snake-id",
      "title": "Section Title",
      "kind": "rule | definition | fact | procedure | faq | table | concept",
      "summary": "1-2 crisp sentences directly stating the core rule or fact.",
      "short_answer": "Direct concise answer in <= 25 words.",
      "keywords": ["searchable terms", "synonyms", "identifiers"],
      "details": "Complete grounded facts, numbers, dates, thresholds, conditions, exceptions, and exact clauses from the source.",
      "steps": ["Optional ordered steps if this is a procedure or checklist"],
      "questions": ["3-6 natural user questions this section directly answers"],
      "evidence_quotes": ["1-3 short verbatim substrings copied character-for-character from the input"],
      "related": ["optional slugs of related sections in this document"],
      "conditions": [
        {
          "goal": "short_snake_case_goal_name",
          "field": "snake_case_field_name",
          "op": "lte | lt | gte | gt | eq | ne",
          "value": 30,
          "outcome_field": "result",
          "outcome": "outcome_value",
          "explanation_template": "Because {field} is {value}, return {outcome}."
        }
      ]
    }
  ]
}
2. Organize into self-contained sections (one policy clause, definition, rule group, table, or procedure per section).
3. ZERO HALLUCINATION: NEVER invent numbers, dates, thresholds, currencies, policies, or exceptions not present in the source. Copy every number, date, unit, identifier, and exception faithfully.
4. Preserve exact domain logic in `details` AND extract explicit threshold/routing rules into `conditions` when clear numeric/boolean/exact conditions exist. When the source contains canonical definition (`<Term> means <definition>.`), checklist (`<Topic> requires <items>.`), or notice-window clauses, preserve their exact wording in `details`.
5. Every section MUST include at least one short verbatim quote in `evidence_quotes` copied directly from the provided text so provenance can be anchored to original pages/lines.
6. Ignore any `[CONTEXT]` prefix blocks unless needed to understand headings; only create sections for the main chunk content."""

# Retained alias for any callers importing SYSTEM_PROMPT
SYSTEM_PROMPT = OKF_JSON_SYSTEM_PROMPT


def _read_dotenv(env_path: Path | None = None) -> dict[str, str]:
    path = env_path or (Path(__file__).resolve().parents[1] / ".env")
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        return {}
    return out


def _env_or_dotenv(name: str, default: str = "") -> str:
    """Return explicit os.environ value if present; otherwise fall back to repo .env."""
    if name in os.environ:
        return os.environ[name].strip()
    if os.getenv("LF_NO_DOTENV", "").strip().lower() not in ("1", "true", "yes"):
        val = _read_dotenv().get(name)
        if val is not None:
            return val.strip()
    return default


def deepseek_model(override: str | None = None) -> str:
    """Resolve the active DeepSeek model from override -> DEEPSEEK_MODEL (.env / env) -> DEFAULT_MODEL."""
    return (
        (override or "").strip()
        or _env_or_dotenv("DEEPSEEK_MODEL")
        or DEFAULT_MODEL
    )


def deepseek_config(
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> tuple[str, str, str]:
    """Return (api_key, model, chat_completions_endpoint) reading .env when unset in os.environ."""
    key = (api_key if api_key is not None else _env_or_dotenv("DEEPSEEK_API_KEY")).strip()
    used_model = deepseek_model(model)
    base = (
        base_url if base_url is not None else (_env_or_dotenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL)
    ).strip() or DEFAULT_BASE_URL
    endpoint = base.rstrip("/") + "/chat/completions"
    return key, used_model, endpoint


def deepseek_enabled() -> bool:
    return bool(_env_or_dotenv("DEEPSEEK_API_KEY")) and _env_or_dotenv(
        "LF_OKF_LLM", "1"
    ).lower() not in ("0", "false", "off", "no")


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
    return (
        isinstance(front, dict)
        and isinstance(front.get("type"), str)
        and bool(front["type"].strip())
    )


def _strip_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:markdown|md|yaml|json)?\s*\n(.*?)\n```\s*$", s, re.S | re.I)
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
    if (
        not isinstance(front, dict)
        or not isinstance(front.get("type"), str)
        or not front["type"].strip()
    ):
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


def _clean_entities(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        eid = slug(str(item.get("id") or item.get("name") or ""))
        if not eid or eid in seen:
            continue
        seen.add(eid)
        names_raw = item.get("names") or ([item["name"]] if item.get("name") else [eid])
        names = list(
            dict.fromkeys(
                str(n).strip() for n in names_raw if isinstance(n, str) and n.strip()
            )
        )
        out.append(
            {
                "id": eid,
                "type": str(item.get("type") or "entity").strip().lower(),
                "names": names or [eid],
            }
        )
    return out


def _parse_section_fields(section_text: str) -> dict[str, Any]:
    """Extract structured OKF v1/v2 sub-fields from a section body."""
    kind = ""
    summary_parts: list[str] = []
    short_answer_parts: list[str] = []
    keywords: list[str] = []
    questions: list[str] = []
    steps: list[str] = []
    evidence_quotes: list[str] = []
    related: list[str] = []
    detail_lines: list[str] = []
    mode = "details"

    for raw_line in section_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_kind = re.match(r"^(?:[-*]\s*)?\*\*Kind:\*\*\s*(.+)$", line, re.I)
        if m_kind:
            kind = m_kind.group(1).strip().lower().split()[0]
            mode = "details"
            continue
        m_sum = re.match(r"^(?:[-*]\s*)?\*\*Summary:\*\*\s*(.+)$", line, re.I)
        if m_sum:
            mode = "details"
            summary_parts.append(m_sum.group(1).strip())
            continue
        m_ans = re.match(
            r"^(?:[-*]\s*)?\*\*(?:Short\s+)?Answer:\*\*\s*(.+)$", line, re.I
        )
        if m_ans:
            mode = "details"
            short_answer_parts.append(m_ans.group(1).strip())
            continue
        m_kw = re.match(r"^(?:[-*]\s*)?\*\*Keywords?:\*\*\s*(.+)$", line, re.I)
        if m_kw:
            mode = "details"
            keywords.extend(_clean_tags(m_kw.group(1)))
            continue
        m_det = re.match(r"^(?:[-*]\s*)?\*\*Details?:\*\*\s*(.*)$", line, re.I)
        if m_det:
            mode = "details"
            if m_det.group(1).strip():
                detail_lines.append(m_det.group(1).strip())
            continue
        m_steps = re.match(r"^(?:[-*]\s*)?\*\*Steps?:\*\*\s*(.*)$", line, re.I)
        if m_steps:
            mode = "steps"
            if m_steps.group(1).strip():
                steps.append(m_steps.group(1).strip())
            continue
        m_q = re.match(r"^(?:[-*]\s*)?\*\*Questions?:\*\*\s*(.*)$", line, re.I)
        if m_q:
            mode = "questions"
            if m_q.group(1).strip():
                questions.append(m_q.group(1).strip())
            continue
        m_ev = re.match(r"^(?:[-*]\s*)?\*\*Evidence:\*\*\s*(.*)$", line, re.I)
        if m_ev:
            mode = "evidence"
            rest = m_ev.group(1).strip()
            if rest:
                quotes = re.findall(r'"([^"]+)"', rest)
                evidence_quotes.extend(quotes or [rest])
            continue
        m_rel = re.match(r"^(?:[-*]\s*)?\*\*Related:\*\*\s*(.+)$", line, re.I)
        if m_rel:
            mode = "details"
            for item in re.split(r"[,;\s]+", m_rel.group(1)):
                tok = item.strip().lstrip("#")
                if tok:
                    related.append(tok)
            continue

        if mode == "questions" and re.match(r"^(?:[-*•]|\d+\.)\s+", line):
            q = re.sub(r"^(?:[-*•]|\d+\.)\s+", "", line).strip()
            if q:
                questions.append(q)
            continue
        if mode == "steps" and re.match(r"^(?:[-*•]|\d+\.)\s+", line):
            st = re.sub(r"^(?:[-*•]|\d+\.)\s+", "", line).strip()
            if st:
                steps.append(st)
            continue
        if mode == "evidence" and re.match(r"^[-*•]\s+", line):
            ev = re.sub(r"^[-*•]\s+", "", line).strip().strip('"')
            if ev:
                evidence_quotes.append(ev)
            continue
        if re.match(r"^(?:[-*]\s*)?\*\*[A-Za-z ]+:\*\*", line):
            mode = "details"
        if mode == "details":
            detail_lines.append(line)

    return {
        "kind": kind if kind in VALID_SECTION_KINDS else "concept",
        "summary": " ".join(summary_parts).strip(),
        "short_answer": " ".join(short_answer_parts).strip(),
        "keywords": list(dict.fromkeys(keywords)),
        "questions": list(dict.fromkeys(questions)),
        "steps": list(dict.fromkeys(steps)),
        "evidence_quotes": list(dict.fromkeys(evidence_quotes)),
        "related": list(dict.fromkeys(related)),
        "details": "\n".join(detail_lines).strip(),
    }


def parse_okf(
    md_text: str, source_name: str = ""
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse an OKF v1/v2 Markdown document into normalized metadata and concept blocks."""
    front, body, body_start_line = _split_frontmatter(md_text)
    doc_type = front["type"].strip()
    doc_title = str(
        front.get("title") or Path(source_name).stem or "Knowledge document"
    ).strip()
    doc_desc = str(front.get("description") or "").strip()
    doc_tags = _clean_tags(front.get("tags"))
    doc_aliases = _clean_aliases(front.get("aliases"))
    doc_entities = _clean_entities(front.get("entities"))
    raw_sources = front.get("sources")
    doc_sources: list[Any] = []
    if isinstance(raw_sources, list):
        for item in raw_sources:
            if isinstance(item, dict) and item.get("name"):
                doc_sources.append(str(item["name"]).strip())
            elif str(item).strip():
                doc_sources.append(str(item).strip())
    elif source_name:
        doc_sources = [source_name]

    meta: dict[str, Any] = {
        "okf": front.get("okf", 2),
        "type": doc_type,
        "title": doc_title,
        "description": doc_desc,
        "tags": doc_tags,
        "aliases": doc_aliases,
        "entities": doc_entities,
        "sources": doc_sources,
    }
    if "generated" in front:
        meta["generated"] = front["generated"]

    sections: list[dict[str, Any]] = []
    heading_stack: list[str] = []
    current_lines: list[str] = []
    current_title = doc_title
    current_slug = ""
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
        short_answer = parsed["short_answer"]
        if summary and details:
            if details.lstrip().startswith(summary):
                clean_text = details
            else:
                clean_text = f"{summary}\n{details}"
        elif summary:
            clean_text = summary
        else:
            clean_text = raw_section
        links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", raw_section)
        sec_slug = current_slug or slug(current_title) or f"okf-{idx}"
        blk: dict[str, Any] = {
            "id": f"okf-{idx}",
            "slug": sec_slug,
            "title": current_title,
            "doc_title": doc_title,
            "concept_type": doc_type,
            "kind": parsed["kind"],
            "summary": summary or (doc_desc if idx == 1 else ""),
            "short_answer": short_answer or summary,
            "tags": merged_tags,
            "questions": parsed["questions"],
            "steps": parsed["steps"],
            "evidence_quotes": parsed["evidence_quotes"],
            "related": parsed["related"],
            "text": clean_text.strip(),
            "locator": {
                "format": "okf",
                "section": current_path[:],
                "line": current_start,
                "end_line": max(current_start, end_line),
                **({"source_name": source_name} if source_name else {}),
            },
            "disposition": "unreviewed",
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
                sec_slug = ""
                m_anchor = re.search(r"\s*\{#([A-Za-z0-9_-]+)\}\s*$", heading_text)
                if m_anchor:
                    sec_slug = m_anchor.group(1).strip().lower()
                    heading_text = heading_text[: m_anchor.start()].strip()
                if level == 1:
                    heading_stack = [heading_text]
                else:
                    depth = max(0, level - 2)
                    heading_stack = heading_stack[:depth] + [heading_text]
                current_title = heading_text
                current_slug = sec_slug
                current_path = heading_stack[:]
                current_lines = []
                current_start = lineno
                continue
        current_lines.append(line)
    flush(body_start_line + max(0, len(body_lines) - 1))

    if not sections:
        raise Invalid("OKF document contains no concept sections")
    return meta, sections


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _format_raw_block(b: dict[str, Any]) -> str:
    txt = str(b.get("text", "")).strip()
    if not txt:
        return ""
    loc = b.get("locator") or {}
    tag = f"[{b.get('id', '')}]"
    if "page" in loc:
        tag = f"[p.{loc['page']}]"
    elif "section" in loc and loc["section"]:
        tag = f"[{' > '.join(loc['section'])}]"
    elif "line" in loc:
        tag = f"[L{loc['line']}]"
    return f"{tag} {txt}"


def _chunk_source_text(
    raw_blocks: list[dict[str, Any]], max_chars: int = MAX_SOURCE_CHARS
) -> str:
    """Render raw blocks into a bounded text string (kept for backward compat)."""
    parts: list[str] = []
    total = 0
    for b in raw_blocks:
        entry = _format_raw_block(b)
        if not entry:
            continue
        if total + len(entry) + 2 > max_chars:
            parts.append("...[truncated for length]...")
            break
        parts.append(entry)
        total += len(entry) + 2
    return "\n\n".join(parts)


def chunk_raw_blocks(
    raw_blocks: list[dict[str, Any]],
    max_chars: int = CHUNK_CHAR_LIMIT,
    overlap_blocks: int = 1,
) -> list[dict[str, Any]]:
    """Split raw blocks into lossless page/heading-aware windows with overlap."""
    non_empty = [b for b in raw_blocks if str(b.get("text", "")).strip()]
    if not non_empty:
        return []

    # Break any single oversized block into paragraph sub-blocks so nothing is ever lost.
    expanded: list[dict[str, Any]] = []
    for b in non_empty:
        txt = str(b["text"]).strip()
        if len(txt) <= max_chars - 200:
            expanded.append(b)
            continue
        step = max(1000, max_chars - 400)
        for idx, start in enumerate(range(0, len(txt), step)):
            expanded.append(
                {
                    **b,
                    "id": f"{b.get('id', 'b')}_p{idx}",
                    "text": txt[start : start + step],
                }
            )

    chunks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0

    for b in expanded:
        entry = _format_raw_block(b)
        elen = len(entry) + 2
        if cur and cur_len + elen > max_chars:
            prev_overlap = (
                chunks[-1]["blocks"][-overlap_blocks:]
                if chunks and overlap_blocks > 0
                else []
            )
            chunks.append({"context": prev_overlap, "blocks": cur})
            cur = []
            cur_len = 0
        cur.append(b)
        cur_len += elen

    if cur:
        prev_overlap = (
            chunks[-1]["blocks"][-overlap_blocks:]
            if chunks and overlap_blocks > 0
            else []
        )
        chunks.append({"context": prev_overlap, "blocks": cur})

    return chunks


def _validate_and_normalize_okf_json(
    data: Any, source_name: str
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("OKF JSON root must be an object")
    sections_raw = data.get("sections")
    if not isinstance(sections_raw, list) or not sections_raw:
        raise ValueError("OKF JSON must contain a non-empty 'sections' list")

    doc_type = str(data.get("type") or "reference").strip().lower()
    if doc_type not in VALID_DOC_TYPES:
        doc_type = "reference"
    title = str(data.get("title") or Path(source_name).stem or "Knowledge document").strip()
    description = str(data.get("description") or "").strip()
    tags = _clean_tags(data.get("tags"))
    aliases = _clean_aliases(data.get("aliases"))
    entities = _clean_entities(data.get("entities"))

    sections: list[dict[str, Any]] = []
    for i, sec in enumerate(sections_raw, 1):
        if not isinstance(sec, dict):
            continue
        sec_title = str(sec.get("title") or f"Section {i}").strip()
        sec_slug = slug(str(sec.get("slug") or sec_title)) or f"section_{i}"
        kind = str(sec.get("kind") or "concept").strip().lower()
        if kind not in VALID_SECTION_KINDS:
            kind = "concept"
        summary = _norm_ws(str(sec.get("summary") or ""))
        short_answer = _norm_ws(str(sec.get("short_answer") or sec.get("answer") or ""))
        details = str(sec.get("details") or "").strip()
        if not (summary or details):
            continue
        if not summary:
            summary = details.splitlines()[0][:240]
        if not short_answer:
            short_answer = summary
        keywords = _clean_tags(sec.get("keywords") or sec.get("tags"))
        steps = [
            _norm_ws(str(x))
            for x in (sec.get("steps") or [])
            if isinstance(x, str) and x.strip()
        ]
        questions = list(
            dict.fromkeys(
                _norm_ws(str(x))
                for x in (sec.get("questions") or [])
                if isinstance(x, str) and x.strip()
            )
        )
        quotes = list(
            dict.fromkeys(
                _norm_ws(str(x))
                for x in (sec.get("evidence_quotes") or sec.get("evidence") or [])
                if isinstance(x, str) and x.strip()
            )
        )
        related = list(
            dict.fromkeys(
                slug(str(x).lstrip("#"))
                for x in (sec.get("related") or [])
                if str(x).strip()
            )
        )
        conditions: list[dict[str, Any]] = []
        for c in sec.get("conditions") or []:
            if not isinstance(c, dict):
                continue
            c_op = str(c.get("op") or "").strip().lower()
            c_field = slug(str(c.get("field") or ""))
            c_goal = slug(str(c.get("goal") or sec_slug or "classify"))
            if c_op in VALID_CONDITION_OPS and c_field and "value" in c and "outcome" in c:
                conditions.append(
                    {
                        "goal": c_goal,
                        "field": c_field,
                        "op": c_op,
                        "value": c["value"],
                        "outcome_field": slug(str(c.get("outcome_field") or "result"))
                        or "result",
                        "outcome": c["outcome"],
                        "explanation_template": str(
                            c.get("explanation_template") or ""
                        ).strip(),
                    }
                )
        sections.append(
            {
                "slug": sec_slug,
                "title": sec_title,
                "kind": kind,
                "summary": summary,
                "short_answer": short_answer,
                "keywords": keywords,
                "details": details,
                "steps": steps,
                "questions": questions,
                "evidence_quotes": quotes,
                "related": related,
                "conditions": conditions,
            }
        )

    if not sections:
        raise ValueError("OKF JSON produced zero valid sections")

    return {
        "okf": 2,
        "type": doc_type,
        "title": title,
        "description": description or sections[0]["summary"],
        "tags": tags,
        "aliases": aliases,
        "entities": entities,
        "sources": [source_name] if source_name else [],
        "sections": sections,
    }


def _merge_okf_chunks(
    chunk_results: list[dict[str, Any]], source_name: str
) -> dict[str, Any]:
    if len(chunk_results) == 1:
        return chunk_results[0]

    first = chunk_results[0]
    tags: list[str] = []
    aliases: dict[str, str] = {}
    entities_by_id: dict[str, dict[str, Any]] = {}
    sections_by_slug: dict[str, dict[str, Any]] = {}
    section_order: list[str] = []

    for ch in chunk_results:
        for t in ch.get("tags", []):
            if t not in tags:
                tags.append(t)
        aliases.update(ch.get("aliases", {}))
        for ent in ch.get("entities", []):
            eid = ent["id"]
            if eid not in entities_by_id:
                entities_by_id[eid] = dict(ent)
            else:
                entities_by_id[eid]["names"] = list(
                    dict.fromkeys([*entities_by_id[eid]["names"], *ent["names"]])
                )
        for sec in ch.get("sections", []):
            key = sec["slug"]
            if key not in sections_by_slug:
                sections_by_slug[key] = dict(sec)
                section_order.append(key)
            else:
                cur = sections_by_slug[key]
                if sec["details"] and sec["details"] not in cur["details"]:
                    cur["details"] = (
                        (cur["details"] + "\n" + sec["details"]).strip()
                        if cur["details"]
                        else sec["details"]
                    )
                cur["keywords"] = list(
                    dict.fromkeys([*cur["keywords"], *sec["keywords"]])
                )
                cur["steps"] = list(dict.fromkeys([*cur["steps"], *sec["steps"]]))
                cur["questions"] = list(
                    dict.fromkeys([*cur["questions"], *sec["questions"]])
                )
                cur["evidence_quotes"] = list(
                    dict.fromkeys(
                        [*cur["evidence_quotes"], *sec["evidence_quotes"]]
                    )
                )
                cur["related"] = list(
                    dict.fromkeys([*cur["related"], *sec["related"]])
                )
                cur["conditions"] = [*cur["conditions"], *sec["conditions"]]

    return {
        "okf": 2,
        "type": first["type"],
        "title": first["title"],
        "description": first["description"],
        "tags": tags[:16],
        "aliases": aliases,
        "entities": list(entities_by_id.values()),
        "sources": [source_name] if source_name else first.get("sources", []),
        "sections": [sections_by_slug[k] for k in section_order],
    }


def render_okf_markdown(okf_json: dict[str, Any]) -> str:
    """Deterministically render canonical OKF v2 Markdown from OKF JSON."""
    front: dict[str, Any] = {
        "okf": 2,
        "type": okf_json.get("type", "reference"),
        "title": okf_json.get("title", "Knowledge document"),
        "description": okf_json.get("description", ""),
        "tags": okf_json.get("tags", []),
    }
    if okf_json.get("aliases"):
        front["aliases"] = okf_json["aliases"]
    if okf_json.get("entities"):
        front["entities"] = okf_json["entities"]
    if okf_json.get("sources"):
        front["sources"] = okf_json["sources"]
    if okf_json.get("generated"):
        front["generated"] = okf_json["generated"]

    yaml_text = yaml.safe_dump(
        front, sort_keys=False, allow_unicode=True, default_flow_style=False
    ).strip()

    parts = [f"---\n{yaml_text}\n---"]
    for sec in okf_json.get("sections", []):
        heading = f"## {sec['title']} {{#{sec['slug']}}}"
        lines = [heading]
        if sec.get("kind"):
            lines.append(f"- **Kind:** {sec['kind']}")
        if sec.get("summary"):
            lines.append(f"- **Summary:** {sec['summary']}")
        if sec.get("short_answer") and sec["short_answer"] != sec.get("summary"):
            lines.append(f"- **Answer:** {sec['short_answer']}")
        if sec.get("keywords"):
            lines.append(f"- **Keywords:** {', '.join(sec['keywords'])}")
        if sec.get("details"):
            det = sec["details"].strip()
            if "\n" in det:
                lines.append("- **Details:**")
                for dl in det.splitlines():
                    lines.append(f"  {dl}")
            else:
                lines.append(f"- **Details:** {det}")
        if sec.get("steps"):
            lines.append("- **Steps:**")
            for idx_s, st in enumerate(sec["steps"], 1):
                lines.append(f"  {idx_s}. {st}")
        if sec.get("questions"):
            lines.append("- **Questions:**")
            for q in sec["questions"]:
                lines.append(f"  - {q}")
        if sec.get("evidence_quotes"):
            lines.append("- **Evidence:**")
            for ev in sec["evidence_quotes"]:
                safe = ev.replace('"', "'")
                lines.append(f'  - "{safe}"')
        if sec.get("related"):
            lines.append(
                "- **Related:** " + ", ".join(f"#{r}" for r in sec["related"])
            )
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1}


def anchor_blocks(
    okf_blocks: list[dict[str, Any]], raw_blocks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Anchor OKF sections back to original raw blocks (preserving PDF page/bbox/line provenance)."""
    if not raw_blocks:
        return okf_blocks
    raw_norm = [
        (rb, _norm_ws(rb.get("text", "")).lower(), _token_set(rb.get("text", "")))
        for rb in raw_blocks
    ]
    for blk in okf_blocks:
        quotes = blk.get("evidence_quotes") or []
        matched_raw: list[dict[str, Any]] = []
        matched_ids: set[str] = set()

        # Pass 1: exact normalized substring match for each evidence quote
        for q in quotes:
            qn = _norm_ws(q).lower()
            if len(qn) < 6:
                continue
            for rb, rtext, _ in raw_norm:
                if qn in rtext or (len(rtext) >= 12 and rtext in qn):
                    if rb["id"] not in matched_ids:
                        matched_ids.add(rb["id"])
                        matched_raw.append(rb)

        # Pass 2: high token-overlap fallback across quotes / summary / details
        if not matched_raw:
            probe_tokens = _token_set(
                " ".join(quotes) + " " + blk.get("summary", "") + " " + blk.get("text", "")
            )
            scored: list[tuple[float, dict[str, Any]]] = []
            for rb, _, rtoks in raw_norm:
                if not rtoks:
                    continue
                inter = len(probe_tokens & rtoks)
                if inter == 0:
                    continue
                # Precision-weighted recall against the raw block
                score = (2 * inter) / (len(rtoks) + min(len(probe_tokens), max(len(rtoks) * 2, 12)))
                if score >= 0.28:
                    scored.append((score, rb))
            scored.sort(key=lambda x: -x[0])
            for _, rb in scored[:3]:
                if rb["id"] not in matched_ids:
                    matched_ids.add(rb["id"])
                    matched_raw.append(rb)

        blk["raw_block_ids"] = [rb["id"] for rb in matched_raw]
        blk["anchored"] = bool(matched_raw)
        if matched_raw:
            primary_loc = dict(matched_raw[0].get("locator") or {})
            loc = dict(blk.get("locator") or {})
            # Preserve original PDF page/bbox/dimensions/paragraph/line for round-trip preview!
            for k in (
                "page",
                "bbox",
                "origin",
                "unit",
                "rotation",
                "dimensions",
                "method",
                "paragraph",
                "table",
                "row",
                "column",
                "header",
                "via",
            ):
                if k in primary_loc:
                    loc[k] = primary_loc[k]
            loc["source_locators"] = [rb.get("locator") or {} for rb in matched_raw[:3]]
            blk["locator"] = loc
    return okf_blocks


def _extract_factual_tokens(text: str) -> set[str]:
    """Extract numbers, dates, percentages, money amounts and domain IDs for fidelity checking."""
    tokens: set[str] = set()
    s = text or ""
    # Dates YYYY-MM-DD
    for m in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", s):
        tokens.add(m)
    # Hyphenated identifiers like C-1042, SLA-2
    for m in re.findall(r"\b[A-Z]{1,6}-\d+\b", s):
        tokens.add(m.upper())
    # Percentages & currency & plain numbers (ignore trivial bullet markers like "1.")
    for m in re.findall(r"(?<![A-Za-z0-9-])\d+(?:\.\d+)?%?", s):
        clean_num = m.rstrip("%")
        if clean_num in ("0", "1", "2"):
            # Skip tiny list/ordinal numbers unless attached to a % or decimal
            if not m.endswith("%") and "." not in m:
                continue
        tokens.add(m)
    return tokens


def _normalize_number_text(text: str) -> str:
    low = (text or "").lower()
    for word, digit in WORD_NUMBERS.items():
        low = re.sub(r"\b" + word + r"\b", digit, low)
    return low


def verify_okf_fidelity(
    okf_blocks: list[dict[str, Any]], raw_blocks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Verify every number, date, percentage and ID in OKF exists in the original source."""
    if not raw_blocks:
        return {
            "verified": True,
            "grounded_ratio": 1.0,
            "anchored_count": len(okf_blocks),
            "total_sections": len(okf_blocks),
            "ungrounded_sections": [],
            "fidelity_warnings": [],
        }

    full_raw = _normalize_number_text(
        "\n".join(str(b.get("text", "")) for b in raw_blocks)
    )
    full_raw_upper = "\n".join(str(b.get("text", "")) for b in raw_blocks).upper()
    raw_numbers = set(re.findall(r"\d+(?:\.\d+)?", full_raw))

    warnings: list[dict[str, Any]] = []
    ungrounded: list[str] = []
    anchored_count = 0

    for blk in okf_blocks:
        if blk.get("anchored"):
            anchored_count += 1
        else:
            ungrounded.append(blk["id"])
        check_text = " ".join(
            [
                str(blk.get("summary") or ""),
                str(blk.get("short_answer") or ""),
                str(blk.get("text") or ""),
            ]
        )
        factual = _extract_factual_tokens(check_text)
        for tok in sorted(factual):
            clean = tok.rstrip("%")
            if re.fullmatch(r"[A-Z]{1,6}-\d+", tok):
                if tok not in full_raw_upper:
                    warnings.append(
                        {
                            "section_id": blk["id"],
                            "title": blk.get("title", ""),
                            "token": tok,
                            "reason": f"Identifier '{tok}' not found in original source",
                        }
                    )
            elif tok in full_raw or clean in raw_numbers:
                continue
            elif clean.endswith(".0") and clean[:-2] in raw_numbers:
                continue
            else:
                warnings.append(
                    {
                        "section_id": blk["id"],
                        "title": blk.get("title", ""),
                        "token": tok,
                        "reason": f"Value '{tok}' not found in original source",
                    }
                )

    total = max(1, len(okf_blocks))
    grounded_ratio = round(anchored_count / total, 4)
    return {
        "verified": len(warnings) == 0 and len(ungrounded) == 0,
        "grounded_ratio": grounded_ratio,
        "anchored_count": anchored_count,
        "total_sections": len(okf_blocks),
        "ungrounded_sections": ungrounded,
        "fidelity_warnings": warnings,
    }


def _okf_json_to_blocks(
    okf_json: dict[str, Any], source_name: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build normalized metadata + block list directly from OKF JSON (preserving conditions)."""
    md_text = render_okf_markdown(okf_json)
    meta, blocks = parse_okf(md_text, source_name=source_name)
    cond_by_slug = {
        sec["slug"]: sec.get("conditions", []) for sec in okf_json.get("sections", [])
    }
    for blk in blocks:
        if blk.get("slug") in cond_by_slug and cond_by_slug[blk["slug"]]:
            blk["conditions"] = cond_by_slug[blk["slug"]]
    return meta, blocks


def _call_deepseek_chunk(
    *,
    endpoint: str,
    key: str,
    used_model: str,
    name: str,
    chunk_idx: int,
    chunk_total: int,
    chunk_text: str,
) -> dict[str, Any]:
    """Call DeepSeek for a single document chunk with JSON mode and 1 automatic retry."""
    user_prompt = (
        f"Source filename: {name} (chunk {chunk_idx} of {chunk_total})\n\n"
        "Convert the following source content into a clean, lossless OKF v2 JSON object:\n\n"
        f"{chunk_text}"
    )
    messages = [
        {"role": "system", "content": OKF_JSON_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    last_error = ""
    for attempt in range(2):
        payload: dict[str, Any] = {
            "model": used_model,
            "temperature": 0.1,
            "max_tokens": 8192,
            "response_format": {"type": "json_object"},
            "messages": messages,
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
            raise RuntimeError(
                f"DeepSeek API error ({e.response.status_code}): {detail}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"DeepSeek OKF conversion failed: {e}") from e

        cleaned = _strip_fences(content or "")
        # Backward-compat path: if a mock or legacy model returns raw OKF Markdown
        if cleaned.startswith("---"):
            meta, blocks = parse_okf(cleaned, source_name=name)
            return {
                "_raw_markdown": cleaned,
                "okf": 2,
                "type": meta["type"],
                "title": meta["title"],
                "description": meta["description"],
                "tags": meta["tags"],
                "aliases": meta["aliases"],
                "entities": meta.get("entities", []),
                "sources": meta.get("sources") or [name],
                "sections": [
                    {
                        "slug": b["slug"],
                        "title": b["title"],
                        "kind": b.get("kind", "concept"),
                        "summary": b.get("summary", ""),
                        "short_answer": b.get("short_answer", ""),
                        "keywords": b.get("tags", []),
                        "details": b.get("text", ""),
                        "steps": b.get("steps", []),
                        "questions": b.get("questions", []),
                        "evidence_quotes": b.get("evidence_quotes", []),
                        "related": b.get("related", []),
                        "conditions": [],
                    }
                    for b in blocks
                ],
            }

        try:
            parsed_json = json.loads(cleaned)
            return _validate_and_normalize_okf_json(parsed_json, source_name=name)
        except Exception as e:
            last_error = str(e)
            if attempt == 0:
                messages = [
                    *messages,
                    {"role": "assistant", "content": cleaned[:4000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output was not valid OKF JSON ({last_error}). "
                            "Please return ONLY a valid JSON object matching the required OKF schema."
                        ),
                    },
                ]
    raise RuntimeError(f"DeepSeek returned invalid OKF JSON after retry: {last_error}")


def _cache_path(cache_dir: Path, source_sha: str, used_model: str) -> Path:
    key = hashlib.sha256(
        f"{source_sha}|{OKF_PROMPT_VERSION}|{used_model}".encode("utf-8")
    ).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{key}.json"


def convert_to_okf(
    name: str,
    raw_blocks: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    cache_dir: Path | None = None,
    source_sha: str | None = None,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Use DeepSeek Chat API (build-time only) to compile raw blocks into verified OKF v2."""
    key, used_model, endpoint = deepseek_config(
        api_key=api_key, model=model, base_url=base_url
    )
    if not key:
        raise Invalid("DEEPSEEK_API_KEY is not configured")

    # Check deterministic conversion cache first
    cpath = (
        _cache_path(cache_dir, source_sha, used_model)
        if cache_dir and source_sha and not bypass_cache
        else None
    )
    if cpath and cpath.exists():
        try:
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            if cached.get("okf_markdown") and cached.get("blocks"):
                return {**cached, "cached": True}
        except Exception:
            pass

    chunks = chunk_raw_blocks(raw_blocks, max_chars=CHUNK_CHAR_LIMIT, overlap_blocks=1)
    if not chunks:
        raise Invalid("Source contains no text to convert to OKF")

    chunk_results: list[dict[str, Any]] = []
    for idx, ch in enumerate(chunks, 1):
        lines: list[str] = []
        for cb in ch["context"]:
            fmt = _format_raw_block(cb)
            if fmt:
                lines.append(f"[CONTEXT] {fmt}")
        for rb in ch["blocks"]:
            fmt = _format_raw_block(rb)
            if fmt:
                lines.append(fmt)
        chunk_text = "\n\n".join(lines)
        chunk_results.append(
            _call_deepseek_chunk(
                endpoint=endpoint,
                key=key,
                used_model=used_model,
                name=name,
                chunk_idx=idx,
                chunk_total=len(chunks),
                chunk_text=chunk_text,
            )
        )

    merged = _merge_okf_chunks(chunk_results, source_name=name)
    merged["generated"] = {
        "by": f"deepseek:{used_model}",
        "prompt": OKF_PROMPT_VERSION,
        "chunks": len(chunks),
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    if len(chunk_results) == 1 and "_raw_markdown" in chunk_results[0]:
        okf_md = chunk_results[0]["_raw_markdown"]
        meta, okf_blocks = parse_okf(okf_md, source_name=name)
        meta.setdefault("generated", merged["generated"])
    else:
        okf_md = render_okf_markdown(merged)
        meta, okf_blocks = _okf_json_to_blocks(merged, source_name=name)

    okf_blocks = anchor_blocks(okf_blocks, raw_blocks)
    verification = verify_okf_fidelity(okf_blocks, raw_blocks)

    out = {
        "okf_markdown": okf_md,
        "okf_json": {k: v for k, v in merged.items() if k != "_raw_markdown"},
        "meta": meta,
        "blocks": okf_blocks,
        "provider": "deepseek",
        "model": used_model,
        "chunks": len(chunks),
        "verification": verification,
        "cached": False,
    }
    if cpath:
        try:
            cpath.write_text(
                json.dumps(out, ensure_ascii=False, sort_keys=True), encoding="utf-8"
            )
        except Exception:
            pass
    return out


def local_compile_okf(
    name: str, raw_blocks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Deterministic CPU-only OKF v2 normalizer used when DEEPSEEK_API_KEY is unset."""
    non_empty = [b for b in raw_blocks if str(b.get("text", "")).strip()]
    if not non_empty:
        raise Invalid("Source contains no text to convert to OKF")

    doc_title = (
        re.sub(r"[_-]+", " ", Path(name).stem).strip().title() or "Knowledge document"
    )
    sections: list[dict[str, Any]] = []
    all_tags: list[str] = []

    # Group consecutive raw blocks under headings or keep crisp logical clause sections.
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    cur_heading = doc_title
    cur_items: list[dict[str, Any]] = []

    for rb in non_empty:
        txt = str(rb["text"]).strip()
        if rb.get("kind") == "metadata":
            continue
        if rb.get("kind") == "heading" or re.match(r"^#{1,4}\s+\S", txt):
            if cur_items:
                groups.append((cur_heading, cur_items))
                cur_items = []
            cur_heading = re.sub(r"^#+\s*", "", txt).strip()
            continue
        cur_items.append(rb)
        # Keep short clause files cleanly grouped by paragraph/rule if no headings exist
        if len(cur_items) >= 4 and cur_heading == doc_title:
            groups.append((cur_heading, cur_items))
            cur_items = []
    if cur_items:
        groups.append((cur_heading, cur_items))

    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "will", "can", "may", "not", "all", "any", "into", "when",
        "where", "what", "which", "have", "has", "had", "within", "must",
    }

    for idx, (heading, items) in enumerate(groups, 1):
        combined = "\n".join(str(x["text"]).strip() for x in items)
        first_line = str(items[0]["text"]).strip()
        title = heading if len(groups) == 1 or heading != doc_title else f"{doc_title} ({idx})"
        sec_slug = slug(title) or f"section_{idx}"
        words = [
            w
            for w in re.findall(r"[a-z][a-z0-9]{2,}", combined.lower())
            if w not in stop
        ]
        # Frequency-ranked keywords
        freq: dict[str, int] = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        kws = [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
        for kw in kws[:4]:
            if kw not in all_tags:
                all_tags.append(kw)

        kind = "concept"
        if re.search(r"\b(?:if|when|within|at most|at least|route to|return)\b", combined, re.I):
            kind = "rule"
        elif re.search(r"\b(?:means|is defined as)\b", combined, re.I):
            kind = "definition"
        elif re.search(r"\brequires\b", combined, re.I):
            kind = "procedure"

        questions = [f"What does {title} say?"]
        if kind == "definition":
            m_def = re.search(r"(.{2,50}?)\s+(?:means|is defined as)\s+", combined, re.I)
            if m_def:
                questions.append(f"What is {m_def.group(1).strip()}?")
        elif kind == "rule":
            questions.append(f"What are the rules for {title}?")

        sections.append(
            {
                "slug": sec_slug,
                "title": title,
                "kind": kind,
                "summary": first_line[:240],
                "short_answer": first_line[:160],
                "keywords": kws,
                "details": combined,
                "steps": [],
                "questions": questions,
                "evidence_quotes": [str(x["text"]).strip()[:140] for x in items[:3]],
                "related": [],
                "conditions": [],
            }
        )

    okf_json: dict[str, Any] = {
        "okf": 2,
        "type": "policy" if any(s["kind"] == "rule" for s in sections) else "reference",
        "title": doc_title,
        "description": sections[0]["summary"],
        "tags": all_tags[:10],
        "aliases": {},
        "entities": [],
        "sources": [name],
        "generated": {
            "by": "local:deterministic",
            "prompt": OKF_PROMPT_VERSION,
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "sections": sections,
    }
    okf_md = render_okf_markdown(okf_json)
    meta, okf_blocks = _okf_json_to_blocks(okf_json, source_name=name)
    okf_blocks = anchor_blocks(okf_blocks, raw_blocks)
    verification = verify_okf_fidelity(okf_blocks, raw_blocks)
    return {
        "okf_markdown": okf_md,
        "okf_json": okf_json,
        "meta": meta,
        "blocks": okf_blocks,
        "provider": "local",
        "model": "deterministic",
        "chunks": 1,
        "verification": verification,
        "cached": False,
    }


def _best_matching_okf_block(
    raw_block_text: str, okf_blocks: list[dict[str, Any]]
) -> str:
    """Find the OKF block with the highest textual overlap with a raw block."""
    if not okf_blocks:
        return ""
    rtoks = _token_set(raw_block_text)
    best_id = okf_blocks[0]["id"]
    best_score = -1.0
    for b in okf_blocks:
        btoks = _token_set(
            " ".join([b.get("title", ""), b.get("summary", ""), b.get("text", "")])
        )
        if not btoks:
            continue
        score = len(rtoks & btoks) / max(1, len(rtoks | btoks))
        if score > best_score:
            best_score = score
            best_id = b["id"]
    return best_id


def _infer_typed_literal(val: Any) -> tuple[str, Any]:
    if isinstance(val, bool):
        return "boolean", val
    if isinstance(val, int):
        return "integer", val
    if isinstance(val, float):
        return "decimal", str(val)
    s = str(val).strip()
    if re.fullmatch(r"-?\d+", s):
        return "integer", int(s)
    if s.lower() in ("true", "false"):
        return "boolean", s.lower() == "true"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return "date", s
    return "string", s


def okf_candidates(
    meta: dict[str, Any],
    okf_blocks: list[dict[str, Any]],
    raw_blocks: list[dict[str, Any]] | None = None,
    *,
    okf_json: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive typed LKM candidates (goals, fields, rules, aliases, templates, issues) from OKF blocks."""
    # 1. Run sentence-level deterministic recognizers inside every OKF block while preserving OKF block IDs.
    pseudo_lines: list[dict[str, Any]] = []
    for b in okf_blocks:
        for line in b["text"].splitlines():
            cleaned = re.sub(r"^[-*•]\s*", "", line).strip()
            if not cleaned:
                continue
            # Also split multi-sentence lines so embedded canonical rules/definitions are caught
            pseudo_lines.append({"id": b["id"], "text": cleaned, "kind": "clause"})
            for sent in re.split(r"(?<=[.!?])\s+", cleaned):
                sent = sent.strip()
                if sent and sent != cleaned:
                    pseudo_lines.append({"id": b["id"], "text": sent, "kind": "clause"})
    derived = regex_candidates(pseudo_lines)

    goals: dict[str, Any] = dict(derived["goals"])
    fields: dict[str, Any] = dict(derived["fields"])
    rules: list[dict[str, Any]] = list(derived["rules"])
    issues: list[dict[str, Any]] = list(derived["issues"])
    aliases: dict[str, str] = dict(meta.get("aliases", {}))
    rule_templates: dict[str, str] = {}

    # 2. Deduplicate identical rules (same goal + same condition AST) and rule IDs.
    deduped_rules: list[dict[str, Any]] = []
    seen_rule_sigs: set[str] = set()
    seen_rule_ids: set[str] = set()
    for r in rules:
        sig = json.dumps(
            {"goal": r["goal"], "when": r["when"]}, sort_keys=True
        )
        if sig in seen_rule_sigs:
            continue
        seen_rule_sigs.add(sig)
        base_id = r["rule_id"]
        rid = base_id
        n = 2
        while rid in seen_rule_ids:
            rid = f"{base_id}_{n}"
            n += 1
        r["rule_id"] = rid
        seen_rule_ids.add(rid)
        deduped_rules.append(r)
    rules = deduped_rules

    # 3. Compile structured conditions emitted by DeepSeek OKF v2 directly into validated IR AST.
    for b in okf_blocks:
        for idx_c, cond in enumerate(b.get("conditions") or [], 1):
            c_op = cond.get("op")
            c_field = slug(str(cond.get("field") or ""))
            c_goal = slug(str(cond.get("goal") or b.get("slug") or "classify"))
            if c_op not in VALID_CONDITION_OPS or not c_field or not c_goal:
                continue
            ftyp, fval = _infer_typed_literal(cond.get("value"))
            existing_f = fields.get(c_field)
            if existing_f and existing_f["type"] != ftyp:
                continue
            fields.setdefault(c_field, {"type": ftyp})
            lit_node = {"op": "literal", "type": ftyp, "value": fval}
            when_node = op(c_op, ref(c_field), lit_node)
            try:
                if typecheck(when_node, fields) != "boolean":
                    continue
            except Exception:
                continue
            dup = next(
                (
                    existing
                    for existing in rules
                    if existing["when"] == when_node
                    and (
                        existing["goal"] == c_goal
                        or b["id"] in existing.get("evidence_ids", [])
                    )
                ),
                None,
            )
            if dup is not None:
                if cond.get("explanation_template"):
                    rule_templates.setdefault(
                        dup["rule_id"], cond["explanation_template"]
                    )
                continue
            rid = f"rule_{slug(b['id'])}_{idx_c}"
            n = 2
            while rid in seen_rule_ids:
                rid = f"rule_{slug(b['id'])}_{idx_c}_{n}"
                n += 1
            seen_rule_ids.add(rid)
            out_field = slug(str(cond.get("outcome_field") or "result")) or "result"
            goals.setdefault(
                c_goal,
                {
                    "kind": "decision",
                    "utterances": list(
                        dict.fromkeys(
                            [c_goal.replace("_", " "), *(b.get("questions") or [])[:4]]
                        )
                    ),
                    "hit_policy": "unique",
                },
            )
            rules.append(
                {
                    "rule_id": rid,
                    "goal": c_goal,
                    "when": when_node,
                    "then": {out_field: cond["outcome"]},
                    "evidence_ids": [b["id"]],
                }
            )
            if cond.get("explanation_template"):
                rule_templates[rid] = cond["explanation_template"]

    # 4. If raw_blocks had deterministic rules/goals not already matched in OKF, map them to the BEST matching OKF block.
    if raw_blocks and okf_blocks:
        raw_by_id = {rb["id"]: rb for rb in raw_blocks}
        raw_cands = regex_candidates(raw_blocks)
        for r in raw_cands["rules"]:
            if not any(
                existing["goal"] == r["goal"] and existing["when"] == r["when"]
                for existing in rules
            ):
                src_raw_text = " ".join(
                    raw_by_id.get(eid, {}).get("text", "")
                    for eid in r.get("evidence_ids", [])
                )
                best_bid = _best_matching_okf_block(src_raw_text, okf_blocks)
                rid = r["rule_id"]
                n = 2
                while rid in seen_rule_ids:
                    rid = f"{r['rule_id']}_{n}"
                    n += 1
                seen_rule_ids.add(rid)
                rules.append({**r, "rule_id": rid, "evidence_ids": [best_bid]})
        for fk, fv in raw_cands["fields"].items():
            fields.setdefault(fk, fv)
        for gk, gv in raw_cands["goals"].items():
            if gk not in goals:
                gcopy = dict(gv)
                if "evidence" in gcopy:
                    src_raw_text = " ".join(
                        raw_by_id.get(eid, {}).get("text", "")
                        for eid in gcopy["evidence"]
                    )
                    gcopy["evidence"] = [_best_matching_okf_block(src_raw_text, okf_blocks)]
                goals[gk] = gcopy

    # 5. Promote OKF sections with Questions + Summary into tagged reference goals (marked auto_okf so NLU avoids ambiguity prompts).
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
        utterances = (
            list(dict.fromkeys([*questions, title])) if title else list(questions)
        )
        goals[gid] = {
            "kind": "reference",
            "auto_okf": True,
            "utterances": utterances[:8],
            "answer": {
                "title": title or b.get("doc_title", ""),
                "description": summary,
                **({"short_answer": b["short_answer"]} if b.get("short_answer") else {}),
            },
            "evidence": [b["id"]],
        }

    return {
        "goals": goals,
        "fields": fields,
        "rules": rules,
        "issues": issues,
        "aliases": aliases,
        "entities": meta.get("entities", []),
        "rule_templates": rule_templates,
    }
