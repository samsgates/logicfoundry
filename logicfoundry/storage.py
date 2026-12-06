"""Transactional revision store, content-addressed blobs and scoped key authentication."""

import contextlib, contextvars, hashlib, json, os, secrets, time, uuid
from pathlib import Path
from sqlalchemy import (
    create_engine,
    MetaData,
    Table,
    Column,
    String,
    Integer,
    Float,
    JSON,
    Index,
    select,
    insert,
    update,
    delete,
    text,
)
from sqlalchemy.exc import IntegrityError
from fastapi import HTTPException

BASE = Path(os.getenv("LF_DATA", ".logicfoundry")).resolve()
BASE.mkdir(parents=True, exist_ok=True)
DB = os.getenv("DATABASE_URL", "sqlite:///" + str(BASE / "catalog.sqlite"))
engine = create_engine(
    DB,
    pool_pre_ping=True,
    connect_args={"timeout": 30, "check_same_thread": False}
    if DB.startswith("sqlite")
    else {},
)
meta = MetaData()
records = Table(
    "lf_records",
    meta,
    Column("tenant", String, primary_key=True),
    Column("kind", String, primary_key=True),
    Column("id", String, primary_key=True),
    Column("rev", Integer, nullable=False),
    Column("body", JSON, nullable=False),
    Column("ts", Float, nullable=False),
)
Index("lf_listing", records.c.tenant, records.c.kind, records.c.ts)
connvar = contextvars.ContextVar("lf_connection", default=None)


def ident():
    return str(uuid.uuid4())


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def init():
    meta.create_all(engine)
    if engine.dialect.name == "sqlite":
        with engine.connect() as c:
            c.exec_driver_sql("PRAGMA journal_mode=WAL")


def fail(code, msg):
    raise HTTPException(code, msg)


@contextlib.contextmanager
def tx(tenant):
    existing = connvar.get()
    if existing:
        if existing[1] != tenant:
            raise RuntimeError("Cross-tenant transaction")
        yield existing[0]
        return
    with engine.begin() as c:
        if engine.dialect.name == "postgresql":
            c.execute(text("SELECT set_config('lf.tenant',:t,true)"), {"t": tenant})
        marker = connvar.set((c, tenant))
        try:
            yield c
        finally:
            connvar.reset(marker)


def clause(t, k, i=None):
    q = (records.c.tenant == t) & (records.c.kind == k)
    return q if i is None else q & (records.c.id == i)


def unpack(row):
    return {**row.body, "id": row.id, "rev": row.rev, "created_at": row.ts}


def get(t, k, i, optional=False):
    with tx(t) as c:
        r = c.execute(select(records).where(clause(t, k, i))).first()
    if r:
        return unpack(r)
    if not optional:
        fail(404, "Resource unavailable")


def listing(t, k):
    with tx(t) as c:
        return [
            unpack(r)
            for r in c.execute(
                select(records)
                .where(clause(t, k))
                .order_by(records.c.ts.desc(), records.c.id)
            )
        ]


def put(t, k, v, i=None, expected=None):
    i = i or ident()
    v = {a: b for a, b in v.items() if a not in ("id", "rev", "created_at")}
    with tx(t) as c:
        if expected is None:
            try:
                with c.begin_nested():
                    c.execute(
                        insert(records).values(
                            tenant=t, kind=k, id=i, rev=1, body=v, ts=time.time()
                        )
                    )
            except IntegrityError:
                fail(409, "Resource already exists")
        else:
            r = c.execute(
                update(records)
                .where(clause(t, k, i), records.c.rev == expected)
                .values(body=v, rev=expected + 1)
            )
            if r.rowcount != 1:
                fail(409, "Revision changed. Reload before saving.")
        return get(t, k, i)


def audit(t, actor, action, resource):
    put(t, "audit", {"actor": actor, "action": action, "resource": resource})


def token(t, actor, role, projects=None):
    raw = secrets.token_urlsafe(36)
    put(
        t,
        "keys",
        {"actor": actor, "role": role, "projects": projects, "active": True},
        sha(raw.encode()),
    )
    return t + "." + raw


def auth(key):
    try:
        t, raw = key.split(".", 1)
    except (AttributeError, ValueError):
        fail(401, "Bearer credential required")
    rec = get(t, "keys", sha(raw.encode()), True)
    if not rec or not rec["active"] or rec.get("expires", float("inf")) <= time.time():
        fail(401, "Credential expired or revoked")
    return {"tenant": t, **rec}


def blob(t, b):
    d = sha(b)
    k = sha(t.encode()) + "/" + d
    if os.getenv("LF_BUCKET"):
        import boto3

        boto3.client("s3", endpoint_url=os.getenv("LF_S3_URL")).put_object(
            Bucket=os.environ["LF_BUCKET"], Key=k, Body=b
        )
    else:
        p = BASE / "objects" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix("." + ident())
        tmp.write_bytes(b)
        os.replace(tmp, p)
    return d


def readblob(t, d):
    if len(d) != 64 or not all(c in "0123456789abcdef" for c in d):
        fail(400, "Invalid digest")
    k = sha(t.encode()) + "/" + d
    if os.getenv("LF_BUCKET"):
        import boto3

        b = (
            boto3.client("s3", endpoint_url=os.getenv("LF_S3_URL"))
            .get_object(Bucket=os.environ["LF_BUCKET"], Key=k)["Body"]
            .read()
        )
    else:
        b = (BASE / "objects" / k).read_bytes()
    if sha(b) != d:
        raise ValueError("Blob hash mismatch")
    return b
