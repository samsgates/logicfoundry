"""Run a paired policy-decision smoke benchmark on isolated synthetic records.

Run as a module with the same local llama-server used by the hybrid Playground.
"""

import argparse
import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]
PROMPT = """You answer policy questions using the supplied policy passages and case facts.
Apply all relevant exceptions. Evaluate only facts that matter to the outcome.
All supplied case facts are authoritative. elapsed_days is the exact number of calendar days
from incident to notice. A conflicting array lists competing observations.
Return one JSON object with status, output and citations (a list of passage IDs).
Use answered for a determinate result. Use needs_evidence for a decisive missing
verified observation, clarify for other missing inputs, conflict for decisive
contradictory observations, and unsupported for an unrelated request. For any
unresolved status set output to null. Give only the requested decision fields.
Use standard calendar-date differences when dates are supplied. A missing fact
matters only if it could change the answer. For a general policy question, answer
from the policy even when there is no individual case."""
CONTRACTS = {
    "route_notice": "route is standard or specialist; verified_outage is a verified observation",
    "notice_window": "window_days is the standard notice period in calendar days",
    "loan_eligible": "eligible is a boolean; staff, approved, days, items_complete are case facts",
    "loan_period": "days is the maximum loan period",
    "policy_explanation": "answer is a short, source-grounded explanation of the policy",
}


FIELDS = {
    "route_notice": ("route", {"enum": ["standard", "specialist"]}),
    "notice_window": ("window_days", {"type": "integer"}),
    "loan_eligible": ("eligible", {"type": "boolean"}),
    "loan_period": ("days", {"type": "integer"}),
    "policy_explanation": ("answer", {"type": "string", "maxLength": 420}),
}


def baseline_schema(goal, source_ids):
    key, field = FIELDS[goal]
    output = {
        "type": "object",
        "properties": {key: field},
        "required": [key],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "policy_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "output", "citations"],
                "properties": {
                    "status": {
                        "enum": [
                            "answered",
                            "clarify",
                            "needs_evidence",
                            "conflict",
                            "unsupported",
                        ]
                    },
                    "output": {"anyOf": [output, {"type": "null"}]},
                    "citations": {
                        "type": "array",
                        "items": {"enum": list(source_ids)},
                        "maxItems": len(source_ids),
                    },
                },
            },
        },
    }


def score(actual, case):
    expected = case["output"]
    output = actual.get("output")
    correct_output = (
        output is None
        if expected is None
        else (
            isinstance(output, dict)
            and all(
                key in output
                and type(output[key]) is type(value)
                and output[key] == value
                for key, value in expected.items()
            )
        )
    )
    if "answer_terms" in case:
        answer = output.get("answer", "") if isinstance(output, dict) else ""
        correct_output = isinstance(answer, str) and all(
            term.casefold() in answer.casefold() for term in case["answer_terms"]
        )
    correct = actual.get("status") == case["status"] and correct_output
    citations = actual.get("citations")
    evidence = (
        isinstance(citations, list)
        and all(isinstance(c, str) for c in citations)
        and set(case.get("required_sources", [])) <= set(citations)
        and set(citations) <= set(case["source_ids"])
    )
    return {
        "correct": correct,
        "evidence_complete": evidence,
        "wrong_definitive": actual.get("status") == "answered" and not correct,
    }


def run(args, cases):
    # Storage initializes at import time. main() points it at a fresh temporary DB.
    from fastapi.testclient import TestClient
    from logicfoundry.app import create
    from logicfoundry.artifact import pack
    from logicfoundry.manage import seed
    from logicfoundry.packs import equipment, lending
    from logicfoundry.storage import blob, init, put, token
    from logicfoundry.thinking import ENGINE
    from logicfoundry.window_template import infer_window

    if not ENGINE.is_available(force=True):
        raise RuntimeError(
            "Start the configured llama-server before running the paired benchmark"
        )
    init()
    seed()
    models = {"equipment-intake": equipment(), "equipment-loans": lending()}
    amended = equipment()
    for block, line in zip(
        amended["blocks"],
        (ROOT / "fixtures/intake-amended.md").read_text().splitlines(),
        strict=True,
    ):
        block["text"] = line
    rules = infer_window(amended["blocks"])
    amended["rules"] = rules["rules"]
    models["intake-amended"] = amended
    digest = blob("demo", pack(amended))
    put(
        "demo",
        "aliases",
        {
            "project": "lab",
            "model": "equipment-intake",
            "environment": "staging",
            "digest": digest,
        },
        "intake-amended:staging",
    )
    headers = {"Authorization": "Bearer " + token("demo", "paired-review", "admin")}
    rows = []
    with (
        TestClient(create("runtime"), headers=headers) as app,
        httpx.Client(
            base_url=(args.rag_url or args.url).rstrip("/") + "/v1/",
            timeout=60,
            trust_env=False,
        ) as llm,
    ):

        def rag(messages, goal, source_ids):
            r = llm.post(
                "chat/completions",
                json={
                    "model": args.rag_model or args.model,
                    "messages": messages,
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": 384,
                    "response_format": baseline_schema(goal, source_ids),
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            r.raise_for_status()
            return json.loads(r.json()["choices"][0]["message"]["content"])

        rag(
            [
                {
                    "role": "user",
                    "content": "Warm-up. No case or policy has been supplied.",
                }
            ],
            "route_notice",
            ["S"],
        )
        for i, case in enumerate(cases):
            alias = case["model"] + ":staging"
            model = models[case["model"]]
            case_id = f"P-{7000 + i}"
            question = case["question"].replace("{case}", case_id)
            facts = case["facts"]
            put("demo", "cases", {"project": "lab", "facts": facts}, case_id)
            # Retrieve using the product index. Give RAG every remaining source as
            # well, so a retrieval miss cannot handicap the generator on this corpus.
            search = app.post(
                "/lkm/v1/retrieve", json={"model": alias, "query": question, "limit": 8}
            )
            search.raise_for_status()
            evidence = {b["id"]: b["text"] for b in search.json()["passages"]}
            for b in model["blocks"]:
                evidence.setdefault(b["id"], b["text"])
            request = (
                "Policy passages:\n"
                + "\n".join(f"[{k}] {v}" for k, v in evidence.items())
                + "\nConfirmed case facts: "
                + (json.dumps(facts) if facts else "(none supplied)")
                + "\nRequested result: "
                + CONTRACTS[case["goal"]]
                + "\nQuestion: "
                + question
            )

            def hybrid():
                response = app.post(
                    "/v1/chat/completions",
                    json={
                        "model": alias,
                        "messages": [{"role": "user", "content": question}],
                        "response_format": {"type": "json_object"},
                        "thinking": "auto",
                        "tool_choice": "none",
                    },
                )
                response.raise_for_status()
                content = json.loads(
                    response.json()["choices"][0]["message"]["content"]
                )
                proof = app.get("/lkm/v1/proofs/" + response.headers["X-LKM-Trace-ID"])
                proof.raise_for_status()
                pipeline = proof.json()["result"].get("pipeline", {})
                return {
                    **content,
                    "model_stages": pipeline.get("thinking", {}).get("stages", []),
                }

            def baseline():
                return rag(
                    [
                        {"role": "system", "content": PROMPT},
                        {
                            "role": "user",
                            "content": "Policy [S]: ship boxes up to 5 kg by post. "
                            "Confirmed facts: weight=4 kg. Requested result: shipping method.",
                        },
                        {
                            "role": "assistant",
                            "content": '{"status":"answered","output":{"method":"post"},"citations":["S"]}',
                        },
                        {"role": "user", "content": request},
                    ],
                    case["goal"],
                    evidence,
                )

            row = {
                "id": case["id"],
                "slice": case["slice"],
                "model": alias,
                "digest": search.json()["digest"],
            }
            scored_case = dict(case, source_ids=list(evidence))
            arms = [("hybrid", hybrid), ("rag", baseline)]
            for name, call in reversed(arms) if i % 2 else arms:
                start = time.perf_counter()
                try:
                    answer = call()
                    if (
                        not isinstance(answer, dict)
                        or "status" not in answer
                        or "output" not in answer
                    ):
                        raise ValueError("Malformed model response")
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                    answer = {"error": str(exc)}
                elapsed = (time.perf_counter() - start) * 1000
                row[name] = {
                    **score(answer, scored_case),
                    "ms": round(elapsed, 1),
                    "answer": answer,
                }
            rows.append(row)

    def counts(group, arm):
        return {
            key: sum(x[arm][key] for x in group)
            for key in ("correct", "wrong_definitive", "evidence_complete")
        } | {
            "n": len(group),
            "errors": sum("error" in x[arm]["answer"] for x in group),
            "median_ms": round(statistics.median(x[arm]["ms"] for x in group), 1),
        }

    return {
        "model": args.model,
        "rag_model": args.rag_model or args.model,
        "fixture_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "hybrid_model_stages": {
            stage: sum(
                stage in row["hybrid"]["answer"].get("model_stages", []) for row in rows
            )
            for stage in ("nlu", "rag_expand", "synthesis")
        },
        "overall": {a: counts(rows, a) for a in ("hybrid", "rag")},
        "by_slice": {
            s: {
                a: counts([r for r in rows if r["slice"] == s], a)
                for a in ("hybrid", "rag")
            }
            for s in sorted({r["slice"] for r in rows})
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="Qwen3.5-0.8B")
    parser.add_argument(
        "--rag-url", help="Alternative OpenAI-compatible llama-server for the baseline"
    )
    parser.add_argument(
        "--rag-model", help="Baseline model alias when using a separate endpoint"
    )
    parser.add_argument(
        "--cases", type=Path, default=ROOT / "fixtures/paired-policy-cases.json"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not cases or len({c["id"] for c in cases}) != len(cases):
        parser.error("Supply a nonempty case set with distinct IDs")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            LF_DATA=tmp,
            DATABASE_URL="sqlite:///" + tmp + "/bench.db",
            LF_BUCKET="",
            LF_ENV="test",
            LF_DEMO="1",
            LF_NO_DOTENV="1",
            LF_SIGNING_KEY="",
            LF_PUBLIC_KEY="",
            THINKING_URL=args.url.rstrip("/"),
            THINKING_MODEL=args.model,
        )
        report = run(args, cases)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return int(any(arm["errors"] for arm in report["overall"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
