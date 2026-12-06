"""Two reference domains. The compiler and evaluator do not import this module."""

from .documents import ref, lit, op


def empty():
    return {
        "format": "lkm/1.0",
        "fields": {},
        "goals": {},
        "blocks": [],
        "rules": [],
        "tools": {},
        "aliases": {},
        "issues": [],
        "examples": [],
    }


def rule(key, goal, when, output, cites):
    return {
        "rule_id": key,
        "goal": goal,
        "when": when,
        "then": output,
        "evidence_ids": cites,
    }


def equipment():
    m = empty()
    m["fields"] = {
        "case_id": {"type": "entity"},
        "incident_date": {"type": "date", "aliases": ["incident on", "incident date"]},
        "notice_date": {"type": "date", "aliases": ["reported on", "notice date"]},
        "elapsed_days": {
            "type": "integer",
            "min": 0,
            "derive": op("days", ref("incident_date"), ref("notice_date")),
            "question": "What are the incident date and the notice date?",
        },
        "verified_outage": {
            "type": "boolean",
            "tool": "get_portal_outage",
            "authority": "connector",
        },
    }
    m["goals"] = {
        "notice_window": {
            "kind": "reference",
            "utterances": [
                "What is the standard notice window?",
                "How long do I have to report a notice?",
                "standard notice window",
            ],
            "answer": {
                "window_days": 30,
                "description": "The standard notice window is 30 calendar days from the incident.",
            },
            "evidence": ["B1"],
        },
        "route_notice": {
            "effective_date_field": "incident_date",
            "utterances": [
                "Does this case go to standard intake?",
                "Where should this notice go?",
                "Does it still go to the normal queue?",
                "route case",
                "route this notice",
            ],
            "hit_policy": "unique",
        },
    }
    m["blocks"] = [
        {"id": i, "text": s, "locator": {"line": n}, "disposition": "approved"}
        for n, (i, s) in enumerate(
            [
                (
                    "B1",
                    "Use standard intake when the notice arrives within 30 calendar days of the incident.",
                ),
                (
                    "E1",
                    "For a verified portal outage, extend the notice window to 45 calendar days.",
                ),
                ("F1", "Route notices outside the applicable window to a specialist."),
            ],
            1,
        )
    ]
    day = ref("elapsed_days")
    out = ref("verified_outage")
    mid = op("and", op("gt", day, lit(30)), op("lte", day, lit(45)))
    m["rules"] = [
        rule(
            "notice.base",
            "route_notice",
            op("lte", day, lit(30)),
            {"route": "standard"},
            ["B1"],
        ),
        rule(
            "notice.extension",
            "route_notice",
            op("and", mid, out),
            {"route": "standard"},
            ["B1", "E1"],
        ),
        rule(
            "notice.fallback",
            "route_notice",
            op("or", op("gt", day, lit(45)), op("and", mid, op("not", out))),
            {"route": "specialist"},
            ["B1", "E1", "F1"],
        ),
    ]
    fam = [r["rule_id"] for r in m["rules"]]
    for r in m["rules"]:
        r["required_rule_family"] = fam
    params = {
        "type": "object",
        "properties": {"case_id": {"type": "string"}},
        "required": ["case_id"],
        "additionalProperties": False,
    }
    m["tools"] = {
        "get_portal_outage": {
            "effect": "read",
            "parameters": params,
            "result": {
                "type": "object",
                "properties": {"verified_outage": {"type": "boolean"}},
                "required": ["verified_outage"],
                "additionalProperties": False,
            },
            "bindings": {"case_id": "case_id"},
            "supplies": "verified_outage",
            "ttl": 300,
        }
    }
    for d in [0, 29, 30, 31, 44, 45, 46, None, -1]:
        for st in [True, False, None, {"conflicting": [True, False]}]:
            f = {}
            status = "answered"
            route = None
            if d is not None:
                f["elapsed_days"] = d
            if st is not None:
                f["verified_outage"] = st
            if d is None:
                status = "clarify"
            elif d < 0:
                status = "invalid_facts"
            elif d <= 30:
                route = "standard"
            elif d > 45:
                route = "specialist"
            elif st is None:
                status = "needs_evidence"
            elif isinstance(st, dict):
                status = "conflict"
            else:
                route = "standard" if st else "specialist"
            m["examples"].append(
                {
                    "goal": "route_notice",
                    "facts": f,
                    "status": status,
                    "output": {"route": route} if route else None,
                }
            )
    m["examples"].append(
        {
            "goal": "route_notice",
            "facts": {"elapsed_days": 42, "verified_outage": True},
            "status": "answered",
            "output": {"route": "standard"},
        }
    )
    m["aliases"] = {"normal queue": "standard intake", "deadline": "notice window"}
    return m


def lending():
    m = empty()
    m["fields"] = {
        "days": {"type": "integer", "min": 0},
        "staff": {"type": "boolean"},
        "approved": {"type": "boolean"},
        "items_complete": {"type": "boolean"},
    }
    m["goals"] = {
        "loan_eligible": {
            "utterances": ["Can I borrow equipment?", "Check my loan eligibility"]
        },
        "loan_period": {
            "kind": "reference",
            "utterances": ["What is the maximum loan period?"],
            "answer": {"days": 14},
            "evidence": ["L1"],
        },
        "loan_checklist": {
            "kind": "reference",
            "utterances": ["Which documents do I need?"],
            "answer": {
                "items": [
                    "staff identification",
                    "asset record",
                    "manager approval for contractors",
                ]
            },
            "evidence": ["L2"],
        },
    }
    m["blocks"] = [
        {
            "id": "L1",
            "text": "Staff and approved contractors may borrow for up to 14 days with a complete checklist.",
            "locator": {"line": 1},
            "disposition": "approved",
        },
        {
            "id": "L2",
            "text": "Collect staff identification, asset record and manager approval for contractors.",
            "locator": {"line": 2},
            "disposition": "approved",
        },
    ]
    cond = op(
        "and",
        op("lte", ref("days"), lit(14)),
        op("or", ref("staff"), ref("approved")),
        ref("items_complete"),
    )
    m["rules"] = [
        rule("loan.yes", "loan_eligible", cond, {"eligible": True}, ["L1", "L2"]),
        rule(
            "loan.no",
            "loan_eligible",
            op("not", cond),
            {"eligible": False},
            ["L1", "L2"],
        ),
    ]
    m["examples"] = [
        {
            "goal": "loan_eligible",
            "facts": {"days": 14, "staff": True, "items_complete": True},
            "status": "answered",
            "output": {"eligible": True},
        },
        {
            "goal": "loan_eligible",
            "facts": {"days": 15},
            "status": "answered",
            "output": {"eligible": False},
        },
        {
            "goal": "loan_eligible",
            "facts": {"days": 1, "staff": True},
            "status": "clarify",
            "output": None,
        },
    ]
    return m
