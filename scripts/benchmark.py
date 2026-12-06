"""HTTP load harness for 10k blocks and 500 decision rules. Uses isolated storage."""

import argparse, concurrent.futures, json, os, pathlib, platform, resource, statistics, subprocess, sys, tempfile, time
import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=900)
    ap.add_argument("--rps", type=int, default=10)
    ap.add_argument("--out", default="benchmark-result.json")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["LF_DATA"] = tmp
        os.environ.pop("DATABASE_URL", None)
        os.environ.pop("LF_BUCKET", None)
        from logicfoundry.storage import init, put, token, blob
        from logicfoundry.artifact import pack
        from logicfoundry.documents import ref, lit, op

        init()
        m = {
            "blocks": [
                {
                    "id": "e" + str(i),
                    "text": f"Operations handbook item {i} for case reference.",
                    "locator": {"line": i + 1},
                }
                for i in range(10000)
            ],
            "fields": {"priority": {"type": "integer"}},
            "rules": [],
            "goals": {},
        }
        for i in range(100):
            goal = "class_" + str(i)
            m["goals"][goal] = {"utterances": [goal]}
            for j in range(5):
                m["rules"].append(
                    {
                        "rule_id": f"{i}-{j}",
                        "goal": goal,
                        "when": op("eq", ref("priority"), lit(j)),
                        "then": {"level": j},
                        "evidence_ids": ["e" + str(i * 5 + j)],
                    }
                )
        started = time.monotonic()
        raw = pack(m)
        build_s = time.monotonic() - started
        digest = blob("bench", raw)
        put(
            "bench",
            "aliases",
            {"model": "bench", "project": "bench", "digest": digest},
            "bench:staging",
        )
        key = token("bench", "bench", "developer")
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "logicfoundry.app:app",
                "--port",
                "18191",
                "--no-access-log",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with httpx.Client(
                base_url="http://127.0.0.1:18191",
                headers={"Authorization": "Bearer " + key},
                trust_env=False,
                timeout=8,
            ) as client:
                for _ in range(120):
                    try:
                        if client.get("/health/ready").status_code == 200:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.25)

                def call(i):
                    start = time.perf_counter()
                    try:
                        if i % 10 < 2:
                            output = (
                                client.post(
                                    "/lkm/v1/retrieve",
                                    json={
                                        "model": "bench:staging",
                                        "query": "handbook item " + str(i),
                                        "limit": 4,
                                    },
                                )
                                .raise_for_status()
                                .json()
                            )
                            ok = bool(output["passages"])
                        else:
                            clarify = i % 10 == 2
                            payload = {
                                "model": "bench:staging",
                                "goal": "class_" + str(i % 100),
                                "facts": {} if clarify else {"priority": i % 5},
                            }
                            v = (
                                client.post("/lkm/v1/evaluate", json=payload)
                                .raise_for_status()
                                .json()
                            )
                            ok = (
                                v["status"] == "clarify"
                                if clarify
                                else v["output"] == {"level": i % 5}
                            )
                    except Exception:
                        ok = False
                    return (time.perf_counter() - start) * 1000, ok

                cold = call(3)
                [call(i) for i in range(20)]
                many = []
                start = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    for i in range(a.seconds * a.rps):
                        time.sleep(max(0, start + i / a.rps - time.monotonic()))
                        many.append(pool.submit(call, i))
                    values = [f.result() for f in many]
                elapsed = time.monotonic() - start
                delays = sorted(v for v, ok in values)
                percent = lambda p: round(
                    delays[min(len(delays) - 1, int(len(delays) * p))], 3
                )
                report = {
                    "model_sha256": digest,
                    "blocks": 10000,
                    "rules": 500,
                    "bytes": len(raw),
                    "build_seconds": build_s,
                    "platform": platform.platform(),
                    "cpu_affinity": len(os.sched_getaffinity(0))
                    if hasattr(os, "sched_getaffinity")
                    else os.cpu_count(),
                    "profile": "70% decision, 20% retrieval, 10% clarification. SQLite and local object storage.",
                    "duration_seconds": elapsed,
                    "target_rps": a.rps,
                    "requests": len(values),
                    "correct": sum(ok for _, ok in values),
                    "errors": sum(not ok for _, ok in values),
                    "cold_ms": cold[0],
                    "p50_ms": percent(0.5),
                    "p95_ms": percent(0.95),
                    "p99_ms": percent(0.99),
                }
                stat = pathlib.Path(f"/proc/{server.pid}/status")
                if stat.exists():
                    report["server_peak_rss"] = [
                        l.split(":", 1)[1].strip()
                        for l in stat.read_text().splitlines()
                        if l.startswith("VmHWM")
                    ][0]
                pathlib.Path(a.out).write_text(json.dumps(report, indent=2))
                print(json.dumps(report, indent=2))
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
