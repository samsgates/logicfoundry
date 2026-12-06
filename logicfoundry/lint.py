"""Finite witness search for overlapping decision-table rows and invalid precedence."""

import itertools
from collections import defaultdict
from datetime import date, timedelta


def walk(n):
    yield n
    for child in n.get("args", []):
        yield from walk(child)


def check_model(m):
    from .engine import Invalid, expression, refs

    blocks = m["blocks"]
    if len({b["id"] for b in blocks}) != len(blocks):
        raise Invalid("Duplicate evidence ID")
    groups = defaultdict(list)
    for r in m["rules"]:
        groups[r["goal"]].append(r)
    for goal, rs in groups.items():
        if m["goals"][goal].get("hit_policy", "unique") == "first":
            if len({r.get("priority", 100) for r in rs}) != len(rs):
                raise Invalid("Declare distinct priorities for a first-hit table")
            continue
        if len(rs) < 2:
            continue
        keys = sorted({k for r in rs for k in refs(r["when"])})
        choices = {}
        seen = set()
        for r in rs:
            for n in walk(r["when"]):
                if n["op"] == "literal" and n["type"] in (
                    "integer",
                    "string",
                    "date",
                    "decimal",
                ):
                    seen.add((n["type"], n["value"]))
        for k in keys:
            field = m["fields"][k]
            typ = field["type"]
            if typ == "boolean":
                vs = [False, True]
            elif typ == "enum":
                vs = field["values"]
            elif typ == "integer":
                vs = sorted(
                    {v + j for t, v in seen if t == "integer" for j in (-1, 0, 1)} | {0}
                )
                vs = [v for v in vs if v >= field.get("min", float("-inf"))]
            elif typ == "string":
                vs = sorted({str(v) for t, v in seen if t == "string"} | {"__other__"})
            elif typ == "date":
                vs = sorted(
                    {
                        (date.fromisoformat(v) + timedelta(days=j)).isoformat()
                        for t, v in seen
                        if t == "date"
                        for j in (-1, 0, 1)
                    }
                    | {"2000-01-01"}
                )
            else:
                vs = []
            choices[k] = vs
        if any(not v for v in choices.values()):
            continue
        size = 1
        for vals in choices.values():
            size *= len(vals)
        if size > 50000:
            raise Invalid("Decision table analysis exceeds the validation budget")
        for vals in itertools.product(*choices.values()):
            env = dict(zip(keys, vals))
            matches = [r for r in rs if expression(r["when"], env, m["fields"])]
            for i, a in enumerate(matches):
                for b in matches[i + 1 :]:
                    if a.get("valid_to", "9999") <= b.get("valid_from", "") or b.get(
                        "valid_to", "9999"
                    ) <= a.get("valid_from", ""):
                        continue
                    raise Invalid(
                        "Overlapping unique-hit rules "
                        + a["rule_id"]
                        + " and "
                        + b["rule_id"]
                        + " for "
                        + str(env)
                    )
