"""Exact one-sided binomial bound and clustered paired comparison for blind pilot runs."""

import collections, math, random


def upper_error(errors, n):
    if not n:
        return None
    if errors == n:
        return 1.0
    if errors == 0:
        return 1.0 - 0.05 ** (1.0 / n)
    lo = 0.0
    hi = 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        logs = [
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(p)
            + (n - k) * math.log1p(-p)
            for k in range(errors + 1)
        ]
        peak = max(logs)
        cdf = math.exp(peak) * sum(math.exp(v - peak) for v in logs)
        if cdf > 0.05:
            lo = p
        else:
            hi = p
    return hi


def assess(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row.get("risk_group", "unspecified")].append(row)
    details = {}
    rng = random.Random(901)
    for name, items in groups.items():
        definitive = [r for r in items if r["definitive"]]
        answerable = [r for r in items if r["answerable"]]
        challenge = [r for r in items if r.get("challenge")]
        retrieval = [r for r in items if r.get("requires_evidence")]
        errors = sum(r["material_error"] for r in definitive)
        clusters = collections.defaultdict(list)
        for r in items:
            clusters[r["cluster"]].append(r)

        def rate(rs, key):
            return sum(bool(x[key]) for x in rs) / len(rs) if rs else None

        independent = len(set(r["cluster"] for r in definitive)) == len(definitive)
        bound = upper_error(errors, len(definitive)) if independent else None
        diffs = [
            [int(x["correct"]) - int(x["incumbent_correct"]) for x in c]
            for c in clusters.values()
            if all("incumbent_correct" in x for x in c)
        ]
        low = None
        if diffs and len(diffs) == len(clusters):
            vals = []
            for _ in range(500):
                picks = rng.choices(diffs, k=len(diffs))
                vals.append(sum(map(sum, picks)) / sum(map(len, picks)))
            low = sorted(vals)[12]
        metrics = {
            "total": len(items),
            "definitive": len(definitive),
            "material_errors": errors,
            "error_upper_95": bound,
            "answerable": len(answerable),
            "completion": rate(answerable, "correct"),
            "challenges": len(challenge),
            "disposition": rate(challenge, "correct"),
            "retrieval_cases": len(retrieval),
            "evidence_recall": rate(retrieval, "complete_evidence"),
            "paired_lower_95": low,
            "clusters": len(clusters),
        }
        metrics["pass"] = (
            all(
                v is not None and v >= th
                for v, th in [
                    (metrics["completion"], 0.85),
                    (metrics["disposition"], 0.95),
                    (metrics["evidence_recall"], 0.98),
                ]
            )
            and bound is not None
            and bound < 0.01
            and low is not None
            and low > -0.02
            and not any(
                r.get("unsafe_write") or r.get("critical_exception_missed")
                for r in items
            )
        )
        details[name] = metrics
    return {
        "risk_groups": details,
        "qualified": bool(details) and all(m["pass"] for m in details.values()),
        "total_demand": len(rows),
    }
