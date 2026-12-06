"""Select a language threshold/margin from labeled development utterances."""

import argparse, json
from pathlib import Path
from logicfoundry.engine import parse_query


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("development_jsonl")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    m = json.loads(Path(args.model).read_text())
    rows = [
        json.loads(v)
        for v in Path(args.development_jsonl).read_text().splitlines()
        if v.strip()
    ]
    if not rows or any(
        r.get("split") != "development" or not r.get("family") for r in rows
    ):
        raise ValueError(
            "Supply independent development examples with explicit family labels"
        )
    best = None
    for th in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        for mar in (0.03, 0.06, 0.1, 0.15):
            m["language_threshold"] = th
            m["language_margin"] = mar
            right = wrong = abstained = 0
            for r in rows:
                goal, _ = parse_query(m, r["text"])
                if goal == r.get("goal"):
                    right += 1
                elif goal is None:
                    abstained += 1
                else:
                    wrong += 1
            score = (right - 4 * wrong, -wrong, right, mar, th)
            if best is None or score > best[0]:
                best = (
                    score,
                    {
                        "language_threshold": th,
                        "language_margin": mar,
                        "correct": right,
                        "wrong_definitive": wrong,
                        "abstained_answerable": abstained,
                        "sample_size": len(rows),
                        "families": len(set(r["family"] for r in rows)),
                    },
                )
    Path(args.out).write_text(json.dumps(best[1], indent=2) + "\n")


if __name__ == "__main__":
    main()
