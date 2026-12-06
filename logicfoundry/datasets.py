"""Dataset -> LKM compiler: use a domain training dataset without training a model.

The thesis behind LogicFoundry is that a small language model plus a compiled
Logical Knowledge Model can stand in for a domain fine-tuned LLM. A team that
would otherwise fine-tune on a question/answer or instruction dataset can upload
that same dataset here. Each record becomes a cited, versioned knowledge section:

* question/answer, instruction (Alpaca), prompt/completion, OpenAI chat
  (``messages``) and ShareGPT (``conversations``) records become FAQ sections.
  Paraphrased questions with the same answer are merged into one section, so the
  section's question list doubles as doc2query training data for retrieval.
* Tabular records with no question/answer columns (product catalogues, tariff
  plans, fee schedules, formularies) become fact sections with generated
  attribute questions.
* Exact duplicates are merged, and the same question with different answers is
  reported as a data-quality issue for review instead of being silently resolved.
* A deterministic slice of paraphrases is held out from indexing, so the build
  scorecard measures recall on questions the model has never seen, the way a
  fine-tuning run would report validation accuracy.

Supported files: ``.jsonl``/``.ndjson``, ``.json`` (array or ``{"data": [...]}``),
``.csv`` and ``.tsv``. Everything is deterministic and CPU-only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from .engine import Invalid

DATASET_EXTENSIONS = frozenset({".jsonl", ".ndjson", ".json", ".csv", ".tsv"})
DATASET_PROMPT_VERSION = "dataset-v1.0"

QUESTION_KEYS = (
    "question",
    "query",
    "prompt",
    "instruction",
    "user",
    "human",
    "q",
    "utterance",
    "input_text",
    "customer",
    "customer_question",
    "patient_question",
    "title",
)
ANSWER_KEYS = (
    "answer",
    "response",
    "output",
    "completion",
    "reply",
    "assistant",
    "gpt",
    "a",
    "target",
    "agent",
    "agent_response",
    "resolution",
    "solution",
    "best_answer",
    "doctor_answer",
    "text",
)
CONTEXT_KEYS = ("input", "context")
CATEGORY_KEYS = (
    "category",
    "topic",
    "intent",
    "label",
    "section",
    "department",
    "product_line",
    "domain",
    "tags",
    "tag",
)
NAME_KEYS = (
    "name",
    "title",
    "product",
    "product_name",
    "plan",
    "plan_name",
    "service",
    "item",
    "sku",
    "code",
    "id",
)
USER_ROLES = {"user", "human", "customer", "patient", "client"}
ASSISTANT_ROLES = {"assistant", "gpt", "bot", "agent", "model", "doctor", "advisor"}

MAX_QUESTIONS_PER_SECTION = 12
MAX_HELDOUT = 200
MAX_TEXT = 6000
OKF_RENDER_LIMIT = 2000


def is_dataset(name: str) -> bool:
    return Path(name or "").suffix.lower() in DATASET_EXTENSIONS


def max_upload_bytes(name: str) -> int:
    """Per-format upload ceiling. Datasets are usually larger than documents."""
    if is_dataset(name):
        return int(os.getenv("LF_MAX_DATASET_MB", "200")) * 1024**2
    return int(os.getenv("LF_MAX_DOCUMENT_MB", "50")) * 1024**2


def max_input_bytes() -> int:
    """Largest payload any converter accepts (the larger of the two ceilings)."""
    return max(max_upload_bytes("x.jsonl"), max_upload_bytes("x.pdf"))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(_clean(v) for v in value if _clean(v))
    if isinstance(value, dict):
        return "; ".join(f"{k}: {_clean(v)}" for k, v in value.items() if _clean(v))
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    return text[:MAX_TEXT]


def _lower_keys(rec: dict[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower().replace(" ", "_").replace("-", "_"): v for k, v in rec.items()}


def iter_records(name: str, data: bytes) -> Iterator[tuple[int, Any]]:
    """Yield (row_number, record) pairs. Row numbers are 1-based lines or items."""
    if b"\0" in data[:65536]:
        raise Invalid("Dataset contains binary content")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise Invalid("Dataset must be UTF-8 encoded") from e
    ext = Path(name).suffix.lower()
    if ext in (".jsonl", ".ndjson"):
        bad = 0
        total = 0
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            total += 1
            try:
                yield n, json.loads(line)
            except json.JSONDecodeError:
                bad += 1
        if total and bad / total > 0.05:
            raise Invalid(f"{bad} of {total} JSONL lines are not valid JSON")
        return
    if ext == ".json":
        try:
            root = json.loads(text)
        except json.JSONDecodeError as e:
            raise Invalid(f"Invalid JSON: {e.msg} at line {e.lineno}") from e
        if isinstance(root, dict):
            for key in ("data", "records", "items", "examples", "rows", "train", "faqs", "questions"):
                if isinstance(root.get(key), list):
                    root = root[key]
                    break
        if not isinstance(root, list):
            raise Invalid("JSON dataset must be an array of records or contain a 'data' array")
        for n, rec in enumerate(root, 1):
            yield n, rec
        return
    if ext in (".csv", ".tsv"):
        csv.field_size_limit(16 * 1024 * 1024)
        sample = text[:8192]
        if ext == ".tsv":
            dialect: Any = csv.excel_tab
        else:
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;|\t")
            except csv.Error:
                dialect = csv.excel
        reader = csv.DictReader(io.StringIO(text), dialect=dialect)
        if not reader.fieldnames:
            raise Invalid("CSV dataset needs a header row")
        for n, row in enumerate(reader, 2):
            yield n, {k: v for k, v in row.items() if k is not None}
        return
    raise Invalid("Unsupported dataset format")


def _pick(rec: dict[str, Any], keys: Iterable[str]) -> tuple[str | None, str]:
    for k in keys:
        if k in rec:
            val = _clean(rec[k])
            if val:
                return k, val
    return None, ""


def _turn_role(turn: dict[str, Any]) -> str:
    t = _lower_keys(turn)
    return str(t.get("role") or t.get("from") or t.get("speaker") or "").strip().lower()


def _turn_text(turn: dict[str, Any]) -> str:
    t = _lower_keys(turn)
    content = t.get("content", t.get("value", t.get("text")))
    if isinstance(content, list):  # OpenAI content parts
        content = " ".join(
            str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type", "text") == "text"
        )
    return _clean(content)


def record_pairs(rec: Any) -> tuple[list[dict[str, str]], dict[str, str] | None, str]:
    """Normalize one record into Q/A pairs, or a table row when it has no Q/A.

    Returns (pairs, table_row, format_name).
    """
    if not isinstance(rec, dict):
        return [], None, "skipped"
    low = _lower_keys(rec)
    _, category = _pick(low, CATEGORY_KEYS)

    turns = low.get("messages") or low.get("conversations") or low.get("conversation") or low.get("dialog")
    if isinstance(turns, list) and turns and all(isinstance(t, dict) for t in turns):
        fmt = "chat" if "messages" in low else "sharegpt"
        pairs: list[dict[str, str]] = []
        pending: str | None = None
        for turn in turns:
            role = _turn_role(turn)
            text = _turn_text(turn)
            if not text:
                continue
            if role in USER_ROLES:
                pending = text
            elif role in ASSISTANT_ROLES and pending:
                pairs.append({"question": pending, "answer": text, "category": category})
                pending = None
        return pairs, None, fmt

    q_key, question = _pick(low, QUESTION_KEYS)
    a_keys = [k for k in ANSWER_KEYS if k != q_key]
    a_key, answer = _pick(low, a_keys)
    if question and answer and q_key != a_key:
        ctx_key, ctx = _pick(low, CONTEXT_KEYS)
        fmt = {
            "instruction": "instruction",
            "prompt": "prompt_completion",
        }.get(q_key or "", "qa")
        if ctx and ctx_key != a_key and ctx not in question:
            question = f"{question}\n{ctx}"
        return [{"question": question, "answer": answer, "category": category}], None, fmt

    row = {str(k).strip(): _clean(v) for k, v in rec.items() if _clean(v) and not isinstance(v, (dict, list))}
    if len(row) >= 2:
        return [], row, "table"
    return [], None, "skipped"


def extract_dataset(name: str, data: bytes) -> list[dict[str, Any]]:
    """Raw provenance blocks, one per Q/A pair or table row (runs in the converter sandbox)."""
    out: list[dict[str, Any]] = []
    skipped = 0
    for row, rec in iter_records(name, data):
        pairs, table, fmt = record_pairs(rec)
        if table is not None:
            text = "\n".join(f"{k}: {v}" for k, v in table.items())
            out.append(
                {
                    "id": f"r{row}",
                    "text": text,
                    "kind": "record",
                    "locator": {"format": "dataset", "row": row, "dataset_format": fmt},
                    "record": {"fields": table},
                    "disposition": "unreviewed",
                }
            )
            continue
        if not pairs:
            skipped += 1
            continue
        for turn, pair in enumerate(pairs, 1):
            bid = f"r{row}" if len(pairs) == 1 else f"r{row}t{turn}"
            out.append(
                {
                    "id": bid,
                    "text": f"Q: {pair['question']}\nA: {pair['answer']}",
                    "kind": "record",
                    "locator": {
                        "format": "dataset",
                        "row": row,
                        "dataset_format": fmt,
                        **({"turn": turn} if len(pairs) > 1 else {}),
                    },
                    "record": pair,
                    "disposition": "unreviewed",
                }
            )
    if not out:
        raise Invalid(
            "No usable records. Provide question/answer, instruction/output, prompt/completion, "
            "chat 'messages' or tabular rows with a header"
        )
    if skipped:
        out[0].setdefault("locator", {})["skipped_records"] = skipped
    return out


# ---------------------------------------------------------------------------
# Compilation into OKF v2 blocks
# ---------------------------------------------------------------------------


def _first_sentence(text: str, limit: int = 220) -> str:
    first = re.split(r"(?<=[.!?])\s+|\n+", text.strip(), maxsplit=1)[0].strip()
    if len(first) > limit:
        first = first[: limit - 1].rsplit(" ", 1)[0] + "…"
    return first


def _title_from_question(q: str) -> str:
    line = q.strip().splitlines()[0] if q.strip() else "Question"
    return line if len(line) <= 90 else line[:89].rsplit(" ", 1)[0] + "…"


def _slug(text: str, fallback: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48].strip("-")
    return s or fallback


_WEAK_WORDS = frozenset(
    {"much", "many", "long", "get", "need", "does", "did", "have", "has", "any", "there", "can", "way", "want"}
)


def _keywords(texts: Iterable[str], limit: int = 8) -> list[str]:
    from .rank import STOPWORDS

    c: Counter[str] = Counter()
    for t in texts:
        for w in re.findall(r"[a-z][a-z0-9]{2,}", t.lower()):
            if w not in STOPWORDS and w not in _WEAK_WORDS:
                c[w] += 1
    return [w for w, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


def _is_heldout(key: str) -> bool:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 4 == 0


def _table_title(fields: dict[str, str], row: int) -> str:
    low = {k.lower().replace(" ", "_"): v for k, v in fields.items()}
    for k in NAME_KEYS:
        if low.get(k):
            return low[k][:90]
    first = next(iter(fields.values()), "")
    return first[:90] if first else f"Record {row}"


def compile_dataset(
    name: str,
    raw_blocks: list[dict[str, Any]],
    *,
    holdout: bool | None = None,
) -> dict[str, Any]:
    """Compile dataset raw blocks into OKF v2 sections (same shape as ``local_compile_okf``)."""
    if holdout is None:
        holdout = os.getenv("LF_DATASET_HOLDOUT", "1").strip().lower() not in ("0", "false", "off", "no")
    records = [b for b in raw_blocks if b.get("record")]
    if not records:
        raise Invalid("Dataset contains no usable records")
    doc_title = re.sub(r"[_-]+", " ", Path(name).stem).strip().title() or "Dataset"
    formats = Counter(str((b.get("locator") or {}).get("dataset_format", "qa")) for b in records)
    skipped = sum(int((b.get("locator") or {}).get("skipped_records", 0)) for b in raw_blocks)

    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    answers_by_question: dict[str, dict[str, list[int]]] = {}
    duplicate_pairs = 0

    for rb in records:
        rec = rb["record"]
        row = int((rb.get("locator") or {}).get("row", 0))
        if "fields" in rec:
            key = "t:" + rb["id"]
            groups[key] = {"kind": "fact", "fields": rec["fields"], "rows": [row], "raw": [rb["id"]], "questions": []}
            order.append(key)
            continue
        q, a = rec["question"], rec["answer"]
        a_key = "a:" + (_norm(a) or a)
        g = groups.get(a_key)
        if g is None:
            g = groups[a_key] = {
                "kind": "faq",
                "answer": a,
                "categories": [],
                "questions": [],
                "q_norms": set(),
                "rows": [],
                "raw": [],
            }
            order.append(a_key)
        qn = _norm(q) or q
        if qn in g["q_norms"]:
            duplicate_pairs += 1
        else:
            g["q_norms"].add(qn)
            g["questions"].append(q)
        if rec.get("category") and rec["category"] not in g["categories"]:
            g["categories"].append(rec["category"])
        g["rows"].append(row)
        g["raw"].append(rb["id"])
        answers_by_question.setdefault(qn, {}).setdefault(a_key, []).append(row)

    sections: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    heldout_total = 0
    used_slugs: Counter[str] = Counter()
    section_of_answer: dict[str, str] = {}

    for idx, key in enumerate(order, 1):
        g = groups[key]
        bid = f"ds-{idx}"
        if g["kind"] == "fact":
            fields = g["fields"]
            title = _table_title(fields, g["rows"][0])
            text = "\n".join(f"{k}: {v}" for k, v in fields.items())
            attrs = [k for k in fields if fields[k] != title][:5]
            questions = [f"What is {title}?", f"Tell me about {title}"] + [
                f"What is the {k.replace('_', ' ')} of {title}?" for k in attrs
            ]
            summary = "; ".join(f"{k}: {v}" for k, v in list(fields.items())[:6])[:240]
            short = summary[:200]
            tags = [w for w in _keywords([title], 4)]
            heldout: list[str] = []
            concept_type = "reference"
        else:
            answer = g["answer"]
            title = _title_from_question(g["questions"][0])
            text = answer
            summary = answer if len(answer) <= 240 else _first_sentence(answer, 240)
            short = _first_sentence(answer)
            questions = list(g["questions"])
            heldout = []
            if (
                holdout
                and heldout_total < MAX_HELDOUT
                and len(questions) >= 2
                and _is_heldout(key)
            ):
                heldout = [questions.pop()]
                heldout_total += 1
            questions = questions[:MAX_QUESTIONS_PER_SECTION]
            tags = [c.lower()[:40] for c in g["categories"][:3]] + _keywords(questions, 5)
            tags = list(dict.fromkeys(t for t in tags if t))[:8]
            concept_type = "faq"
            section_of_answer[key] = bid

        base_slug = _slug(title, f"entry-{idx}")
        used_slugs[base_slug] += 1
        sec_slug = base_slug if used_slugs[base_slug] == 1 else f"{base_slug}-{used_slugs[base_slug]}"
        quote = text.strip().splitlines()[0][:140]
        section_path = [doc_title] + ([g["categories"][0]] if g.get("categories") else [])
        blk = {
            "id": bid,
            "slug": sec_slug,
            "title": title,
            "doc_title": doc_title,
            "concept_type": concept_type,
            "kind": g["kind"],
            "summary": summary,
            "short_answer": short,
            "tags": tags,
            "questions": questions,
            "steps": [],
            "evidence_quotes": [quote],
            "related": [],
            "text": text,
            "locator": {
                "format": "dataset",
                "source_name": name,
                "section": section_path,
                "row": g["rows"][0],
                "rows": g["rows"][:50],
                "source_locators": [{"row": r} for r in g["rows"][:3]],
            },
            "raw_block_ids": g["raw"][:50],
            "anchored": True,
            "disposition": "unreviewed",
        }
        if heldout:
            blk["heldout_questions"] = heldout
        blocks.append(blk)
        sections.append(
            {
                "slug": sec_slug,
                "title": title,
                "kind": g["kind"],
                "summary": summary,
                "short_answer": short,
                "keywords": tags,
                "details": text,
                "steps": [],
                "questions": questions,
                "evidence_quotes": [quote],
                "related": [],
                "conditions": [],
            }
        )

    # Same question, different answers: surface for review rather than guess.
    conflicts: list[dict[str, Any]] = []
    for qn, by_answer in answers_by_question.items():
        if len(by_answer) > 1:
            ids = [section_of_answer[k] for k in by_answer if k in section_of_answer]
            rows = sorted(r for rs in by_answer.values() for r in rs)[:10]
            conflicts.append(
                {
                    "block": ids[0] if ids else None,
                    "blocks": ids,
                    "message": f"Conflicting answers for the same question in rows {', '.join(map(str, rows))}",
                    "kind": "dataset_conflict",
                }
            )

    all_tags = _keywords((b["title"] for b in blocks[:2000]), 10)
    okf_json: dict[str, Any] = {
        "okf": 2,
        "type": "faq" if formats.get("table", 0) < len(records) / 2 else "reference",
        "title": doc_title,
        "description": f"Compiled from dataset {name}: {len(records)} records, {len(blocks)} knowledge sections.",
        "tags": all_tags,
        "aliases": {},
        "entities": [],
        "sources": [name],
        "generated": {
            "by": "local:dataset",
            "prompt": DATASET_PROMPT_VERSION,
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "sections": sections if len(sections) <= OKF_RENDER_LIMIT else [],
    }
    okf_markdown = None
    if len(sections) <= OKF_RENDER_LIMIT:
        from .okf import render_okf_markdown

        okf_markdown = render_okf_markdown(okf_json)
    else:
        okf_json["sections_total"] = len(sections)

    stats = {
        "records": len(records),
        "skipped_records": skipped,
        "formats": dict(formats),
        "sections": len(blocks),
        "faq_sections": sum(1 for b in blocks if b["kind"] == "faq"),
        "fact_sections": sum(1 for b in blocks if b["kind"] == "fact"),
        "merged_paraphrases": sum(len(g["questions"]) - 1 for g in groups.values() if g["kind"] == "faq" and g["questions"]),
        "duplicate_pairs": duplicate_pairs,
        "conflicts": len(conflicts),
        "heldout_questions": heldout_total,
    }
    meta = {
        "okf": 2,
        "type": okf_json["type"],
        "title": doc_title,
        "description": okf_json["description"],
        "tags": all_tags,
        "aliases": {},
        "entities": [],
        "sources": [name],
        "generated": okf_json["generated"],
        "dataset": stats,
    }
    verification = {
        "verified": True,
        "grounded_ratio": 1.0,
        "anchored_count": len(blocks),
        "total_sections": len(blocks),
        "ungrounded_sections": [],
        "fidelity_warnings": [],
        "dataset": stats,
    }
    return {
        "okf_markdown": okf_markdown,
        "okf_json": okf_json,
        "meta": meta,
        "blocks": blocks,
        "issues": conflicts,
        "provider": "local",
        "model": "dataset",
        "chunks": 1,
        "verification": verification,
        "cached": False,
        "stats": stats,
    }


def dataset_candidates(blocks: list[dict[str, Any]], issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Executable candidates from a dataset.

    Answers are scanned with the same sentence recognizers used for documents, but
    only *decision* rules are kept. Every FAQ section stays a retrieval passage;
    turning thousands of answers into reference goals would swamp intent routing.
    """
    from .documents import candidates as regex_candidates

    pseudo: list[dict[str, Any]] = []
    for b in blocks:
        if b.get("kind") != "faq":
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n+", b["text"]):
            sent = sent.strip()
            if 12 <= len(sent) <= 300 and re.search(r"\b(?:if|route to|return)\b", sent, re.I):
                pseudo.append({"id": b["id"], "text": sent, "kind": "clause"})
    derived = regex_candidates(pseudo)
    goals = {k: v for k, v in derived["goals"].items() if v.get("kind") == "decision"}
    rules = [r for r in derived["rules"] if r["goal"] in goals]
    used_fields = set()
    from .engine import refs

    for r in rules:
        used_fields |= set(refs(r["when"]))
    fields = {k: v for k, v in derived["fields"].items() if k in used_fields}
    return {
        "goals": goals,
        "fields": fields,
        "rules": rules,
        "issues": list(issues),
        "aliases": {},
        "entities": [],
        "rule_templates": {},
    }
