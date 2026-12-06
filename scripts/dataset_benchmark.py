"""Time the dataset -> LKM path end to end on a synthetic Q&A dataset.

    .venv/bin/python -m scripts.dataset_benchmark --pairs 20000

Generates N question/answer pairs (two paraphrases per answer), then runs the
public API flow in-process: upload, convert, compile, quick-build and a batch of
chat queries. Reports wall time per stage, artifact size, build scorecard
(including recall on held-out paraphrases) and chat latency percentiles.
Use a throwaway LF_DATA directory; the script refuses to run without one.
"""

import argparse, json, os, random, statistics, sys, time


def synth(n_pairs, seed=7):
    rnd = random.Random(seed)
    nouns = "account card loan claim policy premium refund order delivery plan roaming invoice appointment prescription referral deductible statement transfer device warranty".split()
    verbs = "cancel change update renew dispute activate close upgrade track report".split()
    rows = []
    for i in range(n_pairs // 2):
        n1, n2 = rnd.sample(nouns, 2)
        v = rnd.choice(verbs)
        code = f"KB-{i:06d}"
        ans = f"To {v} a {n1} linked to a {n2}, open {code} in the portal; it takes {rnd.randint(1, 14)} business days."
        rows.append({"question": f"How do I {v} my {n1} for {n2} ({code})?", "answer": ans, "category": n1})
        rows.append({"question": f"What is the process to {v} a {n1} tied to {n2} {code}?", "answer": ans, "category": n1})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--queries", type=int, default=50)
    args = ap.parse_args()
    if not os.getenv("LF_DATA"):
        sys.exit("Set LF_DATA to an empty scratch directory first")

    from fastapi.testclient import TestClient
    from logicfoundry.app import create
    from logicfoundry.jobs import work
    from logicfoundry.storage import init, put, token

    rows = synth(args.pairs)
    payload = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    init()
    tenant = "bench"
    put("_system", "tenants", {}, tenant)
    h = {"Authorization": f"Bearer {token(tenant, 'bench', 'author')}"}
    c = TestClient(create("all"))
    out = {"pairs": len(rows), "dataset_mb": round(len(payload) / 1e6, 2)}

    def stage(name, fn):
        t = time.time()
        r = fn()
        out[name + "_s"] = round(time.time() - t, 2)
        return r

    mid = c.post("/lkm/v1/quick-models", headers=h, json={"name": "Bench", "domain": "general"}).json()["model"]["id"]

    def convert():
        r = c.post(f"/lkm/v1/models/{mid}/sources", headers=h, files={"file": ("bench.jsonl", payload, "application/jsonl")})
        assert r.status_code == 202, r.text
        while work(tenant):
            pass

    stage("convert", convert)
    rep = stage("compile", lambda: c.post(f"/lkm/v1/models/{mid}/compile", headers=h, json={}).json()["report"])
    out["sections"] = rep["concepts"]

    def build():
        r = c.post(f"/lkm/v1/models/{mid}/quick-build", headers=h, json={})
        assert r.status_code == 202, r.text
        while work(tenant):
            pass
        return r.json()

    qb = stage("build", build)
    b = c.get(f"/lkm/v1/builds/{qb['id']}", headers=h).json()
    out["status"] = b["status"]
    out["scorecard"] = b.get("scorecard")
    rnd = random.Random(1)
    lat = []
    hits = 0
    for row in rnd.sample(rows, min(args.queries, len(rows))):
        t = time.time()
        r = c.post("/v1/chat/completions", headers=h, json={"model": qb["preview_alias"], "thinking": "off", "messages": [{"role": "user", "content": row["question"]}]})
        lat.append((time.time() - t) * 1000)
        if row["answer"].split(";")[0][:40] in r.json()["choices"][0]["message"]["content"]:
            hits += 1
    out["chat_first_ms"] = round(lat[0], 1)
    lat = lat[1:] or lat
    out["chat_p50_ms"] = round(statistics.median(lat), 1)
    out["chat_p95_ms"] = round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1)
    out["chat_answer_match"] = round(hits / max(1, args.queries), 3)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
