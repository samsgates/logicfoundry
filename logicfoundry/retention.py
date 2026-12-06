"""Operator retention sweep. Run coordinated with release writes and backups."""

import argparse, os, time
from .storage import *
from .artifact import unpack


def sweep(t, days):
    cutoff = time.time() - days * 86400
    purged = 0
    for kind in ("conversations", "invocations", "proofs"):
        with tx(t) as c:
            purged += c.execute(
                delete(records).where(clause(t, kind), records.c.ts < cutoff)
            ).rowcount
    with tx(t) as c:
        for k in listing(t, "keys"):
            if k.get("expires", float("inf")) < time.time():
                c.execute(delete(records).where(clause(t, "keys", k["id"])))
    for s in listing(t, "sources"):
        if (
            not s.get("retired")
            or s.get("legal_hold")
            or s.get("retired_at", s["created_at"]) > cutoff
        ):
            continue
        mid = s["model"]
        sid = s["id"]
        objects = {s.get("blob")}
        affected = []
        for build in listing(t, "builds"):
            if build["model"] != mid:
                continue
            try:
                m, _ = unpack(readblob(t, build["digest"]))
            except Exception:
                continue
            if any(x.get("source") == sid for x in m["blocks"]):
                affected.append(build)
        with tx(t) as c:
            for build in affected:
                digest = build["digest"]
                objects.add(digest)
                if not get(t, "revoked", digest, True):
                    put(
                        t,
                        "revoked",
                        {"project": s["project"], "reason": "source retirement"},
                        digest,
                    )
                c.execute(delete(records).where(clause(t, "builds", build["id"])))
            for kind in ("jobs", "reviews", "proofs"):
                for row in listing(t, kind):
                    if (
                        sid in str(row)
                        or row.get("model") == mid
                        or row.get("inputs", {}).get("model") == mid
                    ):
                        if row.get("snapshot_blob"):
                            objects.add(row["snapshot_blob"])
                        c.execute(delete(records).where(clause(t, kind, row["id"])))
            model = get(t, "models", mid, True)
            if model:
                d = model["draft"]
                removed = {b["id"] for b in d["blocks"] if b.get("source") == sid}
                d["blocks"] = [b for b in d["blocks"] if b["id"] not in removed]
                d["rules"] = [
                    r for r in d["rules"] if not removed.intersection(r["evidence_ids"])
                ]
                d["goals"] = {
                    k: g
                    for k, g in d["goals"].items()
                    if not removed.intersection(g.get("evidence", []))
                }
                d["issues"].append(
                    {
                        "message": "Source retired. Review dependent definitions and rebuild."
                    }
                )
                put(
                    t,
                    "models",
                    {**model, "draft": d, "approval": None},
                    mid,
                    model["rev"],
                )
            c.execute(delete(records).where(clause(t, "sources", sid)))
            audit(t, "retention", "source.purged", sid)
        referenced = (
            {r.get("blob") for r in listing(t, "sources")}
            | {r.get("digest") for r in listing(t, "builds")}
            | {r.get("snapshot_blob") for r in listing(t, "reviews")}
        )
        for digest in objects - referenced - {None}:
            key = sha(t.encode()) + "/" + digest
            if os.getenv("LF_BUCKET"):
                import boto3

                boto3.client("s3", endpoint_url=os.getenv("LF_S3_URL")).delete_object(
                    Bucket=os.environ["LF_BUCKET"], Key=key
                )
            else:
                (BASE / "objects" / key).unlink(missing_ok=True)
        purged += 1
    return purged


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", required=True)
    ap.add_argument("--days", type=int, required=True)
    a = ap.parse_args()
    if a.days < 1:
        ap.error("Retention must be at least one day")
    print(sweep(a.tenant, a.days))
