"""Safe positive Datalog over finite scalar relations. Variables start with '?'."""

from collections import defaultdict


class RelationError(ValueError):
    pass


class RelationLimit(Exception):
    pass


def variable(x):
    return isinstance(x, str) and x.startswith("?")


def analyze(program):
    arity = {}
    names = set()

    def term(atom):
        rel = atom["relation"]
        args = atom["terms"]
        if (
            not isinstance(args, list)
            or not rel
            or not all(isinstance(x, (str, int, bool)) for x in args)
        ):
            raise RelationError("Invalid relation atom")
        if rel in arity and arity[rel] != len(args):
            raise RelationError("Inconsistent relation arity: " + rel)
        arity[rel] = len(args)

    for fact in program.get("facts", []):
        term(fact)
        if any(variable(x) for x in fact["terms"]):
            raise RelationError("Variables cannot appear in facts")
    for rule in program.get("rules", []):
        if rule["id"] in names:
            raise RelationError("Duplicate relational rule")
        names.add(rule["id"])
        bound = set()
        for atom in rule["body"]:
            if atom.get("negated"):
                raise RelationError("Choose explicit negative evidence predicates")
            term(atom)
            bound.update(x for x in atom["terms"] if variable(x))
        term(rule["head"])
        if not all(x in bound for x in rule["head"]["terms"] if variable(x)):
            raise RelationError("Unbounded head variables")
    return arity


def close(program, limit=2000):
    arities = analyze(program)
    tables = defaultdict(dict)
    operations = 0
    for fact in program.get("facts", []):
        tables[fact["relation"]][tuple(fact["terms"])] = set(fact["evidence_ids"])
    while True:
        added = False
        for rule in program.get("rules", []):
            states = [({}, set(rule["evidence_ids"]))]
            for atom in rule["body"]:
                nxt = []
                for env, cites in states:
                    for row, witness in list(tables[atom["relation"]].items()):
                        operations += 1
                        if operations > limit:
                            raise RelationLimit("Relation closure exceeded budget")
                        candidate = dict(env)
                        for token, val in zip(atom["terms"], row):
                            if variable(token):
                                if token in candidate and candidate[token] != val:
                                    break
                                candidate[token] = val
                            elif token != val:
                                break
                        else:
                            nxt.append((candidate, cites | witness))
                states = nxt
            head = rule["head"]
            for env, cites in states:
                terms = tuple(env[x] if variable(x) else x for x in head["terms"])
                if terms not in tables[head["relation"]]:
                    tables[head["relation"]][terms] = cites
                    added = True
        if not added:
            return tables
