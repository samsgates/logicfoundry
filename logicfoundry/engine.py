"""Pure, bounded decision-table interpreter shared by compilation, testing and serving."""

from __future__ import annotations
import itertools
import re
import time
from collections import defaultdict
from datetime import date, datetime, timezone, timedelta
from decimal import Decimal
from difflib import SequenceMatcher
from jsonschema import Draft202012Validator
from .relations import analyze, close, RelationLimit

COMPARISONS = {"lt", "lte", "gt", "gte", "eq", "ne", "in"}
CONNECTIVES = {"and", "or", "not"}
FUNCTIONS = {
    "days",
    "add_days",
    "count",
    "sum",
    "all",
    "any",
    "lookup",
    "union",
    "exists",
}
SCALAR = {
    "integer",
    "decimal",
    "boolean",
    "string",
    "date",
    "instant",
    "enum",
    "collection",
    "record",
    "entity",
    "duration",
}


class Invalid(ValueError):
    pass


class Missing(Exception):
    def __init__(self, key):
        self.key = key


def normalize(value, spec):
    typ = spec["type"]
    if typ == "boolean" and type(value) is bool:
        return value
    if typ in ("integer", "duration") and type(value) is int:
        return value
    if typ == "decimal" and isinstance(value, str):
        n = Decimal(value)
        if n.is_finite():
            if spec.get("scale") is not None and max(0, -n.as_tuple().exponent) > int(
                spec["scale"]
            ):
                raise Invalid("Decimal scale exceeded")
            return n
    if typ == "date" and isinstance(value, str):
        return date.fromisoformat(value)
    if typ == "instant" and isinstance(value, str):
        t = datetime.fromisoformat(value)
        if t.tzinfo:
            return t.astimezone(timezone.utc)
    if typ == "enum" and value in spec["values"]:
        return value
    if typ in ("entity", "string") and isinstance(value, str):
        return value
    if typ == "collection" and isinstance(value, list):
        return value
    if typ == "record" and isinstance(value, dict):
        return value
    raise Invalid("Invalid value for " + typ)


def refs(node):
    if node["op"] == "ref":
        yield node["path"].removeprefix("case.")
    for a in node.get("args", []):
        yield from refs(a)


def expression(node, facts, fields):
    op = node["op"]
    if op == "literal":
        return normalize(node["value"], node)
    if op == "ref":
        k = node["path"].removeprefix("case.")
        if k not in facts:
            raise Missing(k)
        return normalize(facts[k], fields[k])
    args = node.get("args", [])
    if op in ("and", "or"):
        unknown = None
        for arg in args:
            try:
                v = expression(arg, facts, fields)
            except Missing as e:
                unknown = e
                continue
            if op == "and" and not v:
                return False
            if op == "or" and v:
                return True
        if unknown:
            raise unknown
        return op == "and"
    v = [expression(a, facts, fields) for a in args]
    if op == "relation":
        return tuple(v) in facts.get("__relations__", {}).get(node["name"], {})
    if op == "not":
        return not v[0]
    if op == "eq":
        return v[0] == v[1]
    if op == "ne":
        return v[0] != v[1]
    if op == "lt":
        return v[0] < v[1]
    if op == "lte":
        return v[0] <= v[1]
    if op == "gt":
        return v[0] > v[1]
    if op == "gte":
        return v[0] >= v[1]
    if op == "in":
        return v[0] in v[1]
    if op == "days":
        return (v[1] - v[0]).days
    if op == "add_days":
        return v[0] + timedelta(days=v[1])
    if op == "count":
        return len(v[0])
    if op == "sum":
        return sum(Decimal(str(n)) for n in v[0])
    if op == "all":
        return all(x is True for x in v[0])
    if op == "any":
        return any(x is True for x in v[0])
    if op == "exists":
        return bool(v[0])
    if op == "union":
        return list(dict.fromkeys(v[0] + v[1]))
    if op == "lookup":
        if v[1] not in v[0]:
            raise Missing(str(v[1]))
        return v[0][v[1]]
    raise Invalid("Unknown operator " + op)


def typecheck(n, fields, depth=0):
    if depth > 60:
        raise Invalid("Rule depth exceeded")
    op = n["op"]
    if op == "ref":
        return fields[n["path"].removeprefix("case.")]["type"]
    if op == "literal":
        normalize(n["value"], n)
        return n["type"]
    t = [typecheck(a, fields, depth + 1) for a in n["args"]]
    if op == "relation" and n.get("name"):
        return "boolean"
    if op in ("and", "or") and t and all(x == "boolean" for x in t):
        return "boolean"
    if op == "not" and t == ["boolean"]:
        return "boolean"
    if op in COMPARISONS and len(t) == 2:

        def dimension(a):
            s = fields[a["path"].removeprefix("case.")] if a["op"] == "ref" else a
            return s.get("currency") or s.get("unit")

        left, right = [dimension(a) for a in n["args"]]
        if left != right and (left or right):
            raise Invalid("Incompatible units or currencies")
        if op == "in" and t[1] == "collection":
            return "boolean"
        if op != "in" and (t[0] == t[1] or set(t) <= {"integer", "decimal"}):
            return "boolean"
    allowed = {
        "days": (["date", "date"], "integer"),
        "add_days": (["date", "integer"], "date"),
        "sum": (["collection"], "decimal"),
        "count": (["collection"], "integer"),
        "all": (["collection"], "boolean"),
        "any": (["collection"], "boolean"),
        "exists": (["collection"], "boolean"),
        "union": (["collection", "collection"], "collection"),
        "lookup": (["record", "string"], n.get("returns", "string")),
    }
    if op in allowed and t == allowed[op][0]:
        return allowed[op][1]
    raise Invalid("Invalid operator or operand types: " + op + " " + str(t))


def validate(m):
    ids = set()
    for k, s in m["fields"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", k) or s["type"] not in SCALAR:
            raise Invalid("Invalid field " + k)
    blocks = {b["id"] for b in m["blocks"]}
    group = defaultdict(list)
    for r in m["rules"]:
        rid = r["rule_id"]
        if rid in ids or r["goal"] not in m["goals"]:
            raise Invalid("Duplicate rule or unknown goal: " + rid)
        if not r["evidence_ids"] or not set(r["evidence_ids"]) <= blocks:
            raise Invalid("Unresolved evidence: " + rid)
        if typecheck(r["when"], m["fields"]) != "boolean":
            raise Invalid("Expected boolean condition: " + rid)
        ids.add(rid)
        group[r["goal"]].append(r)
    for r in m["rules"]:
        if not set(r.get("required_rule_family", [])) <= ids:
            raise Invalid("Unresolved rule family: " + r["rule_id"])
    for k, g in m["goals"].items():
        if g.get("kind", "decision") == "decision" and not group[k]:
            raise Invalid("No rules for " + k)
        if not set(g.get("evidence", [])) <= blocks:
            raise Invalid("Missing goal evidence: " + k)
        if g.get("hit_policy", "unique") not in ("unique", "first"):
            raise Invalid("Invalid hit policy")
    arities = analyze(m.get("relations", {}))

    def inspect(n):
        if n["op"] == "relation" and (
            n["name"] not in arities or len(n["args"]) != arities[n["name"]]
        ):
            raise Invalid("Unbound relation: " + n["name"])
        for child in n.get("args", []):
            inspect(child)

    for rule in m["rules"]:
        inspect(rule["when"])
    for atom in m.get("relations", {}).get("facts", []) + m.get("relations", {}).get(
        "rules", []
    ):
        if not atom.get("evidence_ids") or not set(atom["evidence_ids"]) <= blocks:
            raise Invalid("Missing relational evidence")
    ordered_derived(m)
    for name, t in m.get("tools", {}).items():
        Draft202012Validator.check_schema(t["parameters"])
        Draft202012Validator.check_schema(t["result"])
        if not set(t.get("bindings", {}).values()) <= set(m["fields"]):
            raise Invalid("Unknown tool input field: " + name)
    from .lint import check_model

    check_model(m)
    return m


def ordered_derived(m):
    done = set()
    order = []

    def visit(k, stack):
        if k in stack:
            raise Invalid("Cycle in derived fields: " + k)
        if k in done:
            return
        expr = m["fields"][k].get("derive")
        if expr:
            if typecheck(expr, m["fields"]) != m["fields"][k]["type"]:
                raise Invalid("Derived type mismatch: " + k)
            for key in refs(expr):
                visit(key, stack | {k})
            order.append(k)
        done.add(k)

    for k in m["fields"]:
        visit(k, set())
    return order


def result(status, goal, **data):
    return {
        "status": status,
        "goal": goal,
        "output": None,
        "citations": [],
        "missing": [],
        "steps": [],
        **data,
    }


def derive_case_facts(model, facts, limit=2000):
    """Expand relations and derived fields for rule execution and explanations."""
    fields = model["fields"]
    facts = dict(facts)
    if model.get("relations"):
        facts["__relations__"] = close(model["relations"], limit)
    for k in ordered_derived(model):
        if k in facts:
            continue
        try:
            v = expression(fields[k]["derive"], facts, fields)
            facts[k] = (
                v.isoformat()
                if isinstance(v, date)
                else str(v)
                if isinstance(v, Decimal)
                else v
            )
        except Missing:
            pass
    return facts


def active_evidence(blocks, as_of=None):
    day = (as_of or date.today().isoformat())[:10]
    date.fromisoformat(day)
    return {
        block["id"]
        for block in blocks
        if (not block.get("valid_from") or block["valid_from"] <= day)
        and (not block.get("valid_to") or day < block["valid_to"])
    }


def evaluate(m, goal, facts, limit=2000, deadline_ms=250, as_of=None):
    if goal not in m["goals"]:
        return result("unsupported", goal)
    spec = m["goals"][goal]
    fields = m["fields"]
    facts = dict(facts)
    policy_date = as_of or facts.get(spec.get("effective_date_field", ""))
    if isinstance(policy_date, dict) and "conflicting" in policy_date:
        return result(
            "conflict",
            goal,
            missing=[spec["effective_date_field"]]
            if spec.get("effective_date_field")
            else [],
        )
    try:
        available = active_evidence(m["blocks"], policy_date)
    except (ValueError, TypeError):
        return result("invalid_facts", goal, detail="Invalid policy date")
    if spec.get("kind") == "reference":
        if not set(spec["evidence"]) <= available:
            return result(
                "needs_evidence",
                goal,
                question="The cited policy is unavailable for this date.",
            )
        return result(
            "answered", goal, output=spec["answer"], citations=spec["evidence"]
        )

    def priority(k):
        f = fields.get(k, {})
        return (f.get("priority", 100), k)

    try:
        for k, val in facts.items():
            if k not in fields:
                raise Invalid("Unknown input " + k)
            if isinstance(val, dict) and "conflicting" in val:
                for v in val["conflicting"]:
                    normalize(v, fields[k])
            else:
                normalize(val, fields[k])
        facts = derive_case_facts(m, facts, limit)
        for k, s in fields.items():
            complete = s.get("complete_if")
            if complete and facts.get(complete) is not True:
                facts.pop(k, None)
            if k in facts and s.get("min") is not None:
                value = facts[k]
                values = (
                    value["conflicting"]
                    if isinstance(value, dict) and "conflicting" in value
                    else [value]
                )
                if any(normalize(item, s) < s["min"] for item in values):
                    raise Invalid("Below minimum: " + k)
        day = (policy_date or "")[:10]
        all_rules = [r for r in m["rules"] if r["goal"] == goal]
        if not day and any(r.get("valid_from") or r.get("valid_to") for r in all_rules):
            return result(
                "clarify", goal, question="Which effective date should I use?"
            )
        rs = [
            r
            for r in all_rules
            if (not r.get("valid_from") or day >= r["valid_from"])
            and (not r.get("valid_to") or day < r["valid_to"])
        ]
        rs.sort(key=lambda r: (r.get("priority", 100), r["rule_id"]))
        cite = list(dict.fromkeys(e for r in rs for e in r["evidence_ids"]))
        dependencies = set(spec.get("evidence", [])) | set(cite)
        for atom in m.get("relations", {}).get("facts", []) + m.get(
            "relations", {}
        ).get("rules", []):
            dependencies.update(atom["evidence_ids"])
        if not dependencies <= available:
            return result(
                "needs_evidence",
                goal,
                question="The cited policy is unavailable for this date.",
            )
        if not rs:
            return result("needs_evidence", goal)
        used = set(k for r in rs for k in refs(r["when"]))
        missing = [
            k
            for k in sorted(used, key=priority)
            if k not in facts
            or isinstance(facts[k], dict)
            and "conflicting" in facts[k]
        ]
        finite = {}
        unbounded = set()
        for k in missing:
            if k in facts:
                finite[k] = facts[k]["conflicting"]
            elif fields[k]["type"] == "boolean":
                finite[k] = [False, True]
            elif fields[k]["type"] == "enum":
                finite[k] = fields[k]["values"]
            else:
                unbounded.add(k)
        branches = []
        start = time.monotonic()
        for i, vals in enumerate(itertools.product(*finite.values())):
            if i >= limit or (time.monotonic() - start) * 1000 > deadline_ms:
                return result("limit_reached", goal)
            assigned = dict(zip(finite, vals))
            env = {**facts, **assigned}
            matches = []
            unknown = set()
            for r in rs:
                try:
                    match = expression(r["when"], env, fields)
                except Missing as e:
                    unknown.add(e.key)
                    continue
                if match:
                    matches.append(r)
                    if spec.get("hit_policy") == "first":
                        break
            branches.append((assigned, matches, unknown))
        unknown = set().union(*(b[2] for b in branches))
        if not branches:
            return result("invalid_facts", goal)
        if any(len(b[1]) > 1 for b in branches):
            return result("conflict", goal, citations=cite)
        import json

        def signature(b):
            return json.dumps(b[1][0]["then"], sort_keys=True) if b[1] else ""

        signatures = {signature(b) for b in branches}
        if not unknown and len(signatures) == 1 and "" not in signatures:
            chosen = {r["rule_id"]: r for _, matches, _ in branches for r in matches}
            return result(
                "answered",
                goal,
                output=next(iter(chosen.values()))["then"],
                citations=list(
                    dict.fromkeys(e for r in chosen.values() for e in r["evidence_ids"])
                ),
                steps=[
                    {"type": "rule", "rule_id": k, "evidence_ids": r["evidence_ids"]}
                    for k, r in chosen.items()
                ],
            )
        decisive = set(unknown)
        for k in finite:
            groups = defaultdict(set)
            for b in branches:
                groups[tuple((n, str(v)) for n, v in b[0].items() if n != k)].add(
                    signature(b)
                )
            if any(len(v) > 1 for v in groups.values()):
                decisive.add(k)
        if not decisive:
            return result("needs_evidence", goal, citations=cite)
        k = sorted(decisive, key=priority)[0]
        f = fields[k]
        # Only publish a conditional outcome when every admissible completion
        # of the other missing fields agrees and a rule actually matched.
        options = []
        if k in finite and len(finite[k]) <= 16:
            for value in finite[k]:
                worlds = [branch for branch in branches if branch[0][k] == value]
                if any(
                    unknowns or len(matches) != 1 for _, matches, unknowns in worlds
                ):
                    continue
                if len({signature(world) for world in worlds}) != 1:
                    continue
                supporting = {
                    matches[0]["rule_id"]: matches[0] for _, matches, _ in worlds
                }
                options.append(
                    {
                        "field": k,
                        "value": value,
                        "output": worlds[0][1][0]["then"],
                        "rules": list(supporting),
                        "citations": list(
                            dict.fromkeys(
                                eid
                                for rule in supporting.values()
                                for eid in rule["evidence_ids"]
                            )
                        ),
                    }
                )
        conditional = {"conditional_outcomes": options} if options else {}
        if k in facts and isinstance(facts[k], dict):
            return result("conflict", goal, citations=cite, missing=[k], **conditional)
        return result(
            "needs_evidence" if f.get("tool") else "clarify",
            goal,
            missing=[k],
            citations=cite,
            question=f.get("question", "Please provide " + k.replace("_", " ") + "."),
            next_tool=f.get("tool"),
            **conditional,
        )
    except RelationLimit:
        return result("limit_reached", goal)
    except (ValueError, TypeError, KeyError, ArithmeticError) as e:
        return result("invalid_facts", goal, detail=str(e))


def parse_query(m, text):
    clean = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))
    q = clean(re.sub(r"\b[A-Za-z]+-\d+\b", "", text))
    scores = []
    for alias, target in sorted(
        m.get("aliases", {}).items(), key=lambda kv: -len(kv[0])
    ):
        q = re.sub(r"\b" + re.escape(clean(alias)) + r"\b", clean(target), q)
    for goal, s in m["goals"].items():
        for phrase in [goal.replace("_", " "), *s.get("utterances", [])]:
            p = clean(phrase)
            a, b = set(q.split()), set(p.split())
            score = max(
                SequenceMatcher(None, q, p).ratio(), len(a & b) / max(1, len(a | b))
            )
            scores.append((score, goal))
    best = {}
    for score, g in scores:
        best[g] = max(best.get(g, 0), score)
    ranked = sorted(best, key=lambda g: (-best[g], g))
    if not ranked or best[ranked[0]] < m.get("language_threshold", 0.52):
        return None, []
    rivals = [
        g for g in ranked if best[ranked[0]] - best[g] < m.get("language_margin", 0.06)
    ]
    return (ranked[0] if len(rivals) == 1 else None), rivals
