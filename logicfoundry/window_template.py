"""Authoring template for dated notice workflows. Only affects draft generation."""

import re
from .documents import ref, lit, op, slug


def infer_window(blocks):
    base = extension = fallback = None
    for b in blocks:
        raw_text = str(b.get("text", ""))
        candidates_text = [" ".join(raw_text.split()).strip()]
        for line in raw_text.splitlines():
            clean = re.sub(r"^[-*•]\s*", "", line).strip()
            if clean:
                candidates_text.append(clean)
                for sent in re.split(r"(?<=[.!?])\s+", clean):
                    sent = sent.strip()
                    if sent:
                        candidates_text.append(sent)
        for text in candidates_text:
            match = re.fullmatch(
                r"Use (.+?) when the notice arrives within (\d+) calendar days of the incident\.",
                text,
                re.I,
            )
            if match:
                base = (b, match[1], int(match[2]))
            match = re.fullmatch(
                r"For a verified (.+?), extend the notice window to (\d+) calendar days\.",
                text,
                re.I,
            )
            if match:
                extension = (b, match[1], int(match[2]))
            match = re.fullmatch(
                r"Route notices outside the applicable window to (?:a |an )?(.+?)\.",
                text,
                re.I,
            )
            if match:
                fallback = (b, match[1])
    if not (base and extension and fallback):
        return None
    b, normal, low = base
    e, condition, high = extension
    f, other = fallback
    if high <= low:
        raise ValueError("The extension must exceed the base window")
    flag = "verified_" + slug(condition.removeprefix("portal "))
    days = ref("elapsed_days")
    mid = op("and", op("gt", days, lit(low)), op("lte", days, lit(high)))
    all_ids = [b["id"], e["id"], f["id"]]
    family = ["notice.base", "notice.extension", "notice.fallback"]
    rules = []
    for rid, cond, target, cites in [
        (
            family[0],
            op("lte", days, lit(low)),
            normal.removesuffix(" intake"),
            [all_ids[0]],
        ),
        (
            family[1],
            op("and", mid, ref(flag)),
            normal.removesuffix(" intake"),
            all_ids[:2],
        ),
        (
            family[2],
            op("or", op("gt", days, lit(high)), op("and", mid, op("not", ref(flag)))),
            other,
            all_ids,
        ),
    ]:
        rules.append(
            {
                "rule_id": rid,
                "goal": "route_notice",
                "when": cond,
                "then": {"route": target},
                "evidence_ids": cites,
                "required_rule_family": family,
            }
        )
    fields = {
        "incident_date": {"type": "date"},
        "notice_date": {"type": "date"},
        "elapsed_days": {
            "type": "integer",
            "min": 0,
            "derive": op("days", ref("incident_date"), ref("notice_date")),
        },
        flag: {"type": "boolean", "question": "Was the " + condition + " verified?"},
    }
    return {
        "rules": rules,
        "fields": fields,
        "goals": {
            "route_notice": {
                "utterances": ["Where should this notice go?", "Route this notice"],
                "hit_policy": "unique",
            },
            "notice_window": {
                "kind": "reference",
                "answer": {"window_days": low},
                "evidence": [all_ids[0]],
                "utterances": ["What is the standard notice window?"],
            },
        },
    }
