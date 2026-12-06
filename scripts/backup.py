"""Portable offline snapshot. Use a fresh database and matching object-storage backend to restore."""

import argparse, json, os, pathlib, time, zipfile, hashlib, tempfile
from sqlalchemy import select, insert, func
from logicfoundry.storage import (
    engine,
    records,
    tx,
    canonical,
    sha,
    readblob,
    blob,
    init,
    BASE,
)


def create(dest):
    with tx("_system") as c:
        tenants = [
            x.id
            for x in c.execute(
                select(records.c.id).where(
                    records.c.tenant == "_system", records.c.kind == "tenants"
                )
            )
        ]
    names = ["_system", *tenants, *["fixture-" + t for t in tenants]]
    saved = []
    objects = set()
    for tenant in names:
        with tx(tenant) as c:
            for row in c.execute(select(records).where(records.c.tenant == tenant)):
                v = dict(row._mapping)
                saved.append(v)
                if v["kind"] == "reviews" and v["body"].get("snapshot_blob"):
                    objects.add((tenant, v["body"]["snapshot_blob"]))
                if v["kind"] == "sources":
                    objects.add((tenant, v["body"]["blob"]))
                if v["kind"] in ("builds", "aliases", "proofs") and v["body"].get(
                    "digest"
                ):
                    objects.add((tenant, v["body"]["digest"]))
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as z:
        catalog = canonical(saved)
        z.writestr("catalog.json", catalog)
        z.writestr(
            "manifest.json",
            canonical(
                {
                    "format": 1,
                    "catalog_hash": sha(catalog),
                    "objects": sorted(objects),
                    "created": time.time(),
                }
            ),
        )
        for t, d in objects:
            z.writestr("objects/" + sha(t.encode()) + "/" + d, readblob(t, d))
    os.chmod(dest, 0o600)


def restore(src):
    init()
    with zipfile.ZipFile(src) as z:
        manifest = json.loads(z.read("manifest.json"))
        catalog = z.read("catalog.json")
        if manifest["format"] != 1 or sha(catalog) != manifest["catalog_hash"]:
            raise ValueError("Invalid snapshot")
        rows = json.loads(catalog)
        for t in {r["tenant"] for r in rows}:
            with tx(t) as c:
                if c.execute(
                    select(func.count())
                    .select_from(records)
                    .where(records.c.tenant == t)
                ).scalar():
                    raise ValueError("Restore requires an empty destination")
        for tenant, d in manifest["objects"]:
            data = z.read("objects/" + sha(tenant.encode()) + "/" + d)
            if sha(data) != d:
                raise ValueError("Corrupt object")
            blob(tenant, data)
        from sqlalchemy import text

        with engine.begin() as c:
            for t in sorted({r["tenant"] for r in rows}):
                if engine.dialect.name == "postgresql":
                    c.execute(text("select set_config('lf.tenant',:t,true)"), {"t": t})
                c.execute(insert(records), [r for r in rows if r["tenant"] == t])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("create", "restore"))
    p.add_argument("file")
    args = p.parse_args()
    (create if args.action == "create" else restore)(args.file)


if __name__ == "__main__":
    main()
