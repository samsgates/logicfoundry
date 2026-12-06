import base64, io, json, os, re, sqlite3, tempfile, zipfile
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PrivateFormat,
    NoEncryption,
    PublicFormat,
)
from .storage import BASE, canonical, sha
from .engine import validate, Invalid


def private():
    val = os.getenv("LF_SIGNING_KEY")
    if val:
        return Ed25519PrivateKey.from_private_bytes(
            base64.b64decode(val, validate=True)
        )
    if os.getenv("LF_ENV") == "production":
        raise Invalid("Signing key required")
    p = BASE / "development-signing-key"
    if not p.exists():
        import tempfile

        with tempfile.NamedTemporaryFile(dir=BASE, delete=False) as f:
            f.write(
                Ed25519PrivateKey.generate().private_bytes(
                    Encoding.Raw, PrivateFormat.Raw, NoEncryption()
                )
            )
            name = f.name
        try:
            os.link(name, p)
        except FileExistsError:
            pass
        finally:
            os.unlink(name)
    return Ed25519PrivateKey.from_private_bytes(p.read_bytes())


def public():
    v = os.getenv("LF_PUBLIC_KEY")
    if v:
        return Ed25519PublicKey.from_public_bytes(base64.b64decode(v, validate=True))
    if os.getenv("LF_ENV") == "production":
        raise Invalid("Trusted public key required")
    return private().public_key()


STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def _block_index_row(b):
    title = str(b.get("title") or b.get("doc_title") or "")
    sec = b.get("locator", {}).get("section") or []
    section = " ".join(str(x) for x in sec) if isinstance(sec, list) else str(sec)
    raw_tags = b.get("tags") or []
    tags_list = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else [str(raw_tags)]
    if b.get("concept_type"):
        tags_list.append(str(b["concept_type"]))
    tags = " ".join(tags_list)
    questions = b.get("questions") or []
    summary_parts = [str(b.get("summary") or "")]
    if isinstance(questions, list):
        summary_parts.extend(str(q) for q in questions)
    summary = " ".join(p for p in summary_parts if p).strip()
    return (b["id"], title, section, tags, summary, b["text"])


def index(blocks):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "evidence.db"
        with sqlite3.connect(p) as c:
            c.execute(
                "create virtual table blocks using fts5("
                "id UNINDEXED, title, section, tags, summary, body, "
                "tokenize='porter unicode61')"
            )
            c.executemany(
                "insert into blocks values (?,?,?,?,?,?)",
                [_block_index_row(b) for b in sorted(blocks, key=lambda x: x["id"])],
            )
        c.close()
        return p.read_bytes()


def _render_domain_okf(model):
    all_tags = sorted(
        {
            str(t).strip().lower()
            for b in model["blocks"]
            for t in (b.get("tags") or [])
            if str(t).strip()
        }
    )
    front = ["---", "type: domain_knowledge", "title: Domain evidence"]
    if all_tags:
        front.append("tags: [" + ", ".join(all_tags) + "]")
    front.append("---")
    sections = []
    for b in model["blocks"]:
        heading = b.get("title") or b["id"]
        lines = [f"## {heading} ({b['id']})" if heading != b["id"] else f"## {b['id']}"]
        if b.get("summary"):
            lines.append(f"- **Summary:** {b['summary']}")
        if b.get("tags"):
            lines.append("- **Keywords:** " + ", ".join(str(t) for t in b["tags"]))
        lines.append("")
        lines.append(b["text"])
        sections.append("\n".join(lines))
    return ("\n".join(front) + "\n\n" + "\n\n".join(sections)).encode()


def pack(model):
    validate(model)
    data = {"model.json": canonical(model), "index.sqlite": index(model["blocks"])}
    data.update(
        {
            "knowledge/domain.md": _render_domain_okf(model),
            "logic/rules.json": canonical(model["rules"]),
            "logic/types.json": canonical(model["fields"]),
            "language/goals.json": canonical(model["goals"]),
            "language/aliases.json": canonical(model.get("aliases", {})),
            "tools/contracts.json": canonical(model.get("tools", {})),
            "tests/examples.json": canonical(model.get("examples", [])),
            "evidence/locators.json": canonical(
                {b["id"]: b.get("locator", {}) for b in model["blocks"]}
            ),
        }
    )
    manifest = canonical(
        {
            "format": "lkm/1.0",
            "compiler": "logicfoundry/1.0",
            "key_id": os.getenv("LF_KEY_ID", "default"),
            "members": {k: {"sha256": sha(v), "size": len(v)} for k, v in data.items()},
        }
    )
    data.update(
        {"manifest.json": manifest, "signature.ed25519": private().sign(manifest)}
    )
    dest = io.BytesIO()
    with zipfile.ZipFile(dest, "w") as z:
        for k in sorted(data):
            z.writestr(zipfile.ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0)), data[k])
    return dest.getvalue()


def unpack(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        if (
            len(names) != len(set(names))
            or not {"model.json", "index.sqlite", "manifest.json", "signature.ed25519"}
            <= set(names)
            or not set(names)
            <= {
                "model.json",
                "index.sqlite",
                "manifest.json",
                "signature.ed25519",
                "knowledge/domain.md",
                "logic/rules.json",
                "logic/types.json",
                "language/goals.json",
                "language/aliases.json",
                "tools/contracts.json",
                "tests/examples.json",
                "evidence/locators.json",
            }
            or sum(f.file_size for f in z.infolist()) > 160 * 1024**2
        ):
            raise Invalid("Invalid bundle members or size")
        manifest = z.read("manifest.json")
        public().verify(z.read("signature.ed25519"), manifest)
        m = json.loads(manifest)
        if m["format"] != "lkm/1.0" or set(m["members"]) != set(names) - {
            "manifest.json",
            "signature.ed25519",
        }:
            raise Invalid("Unsupported artifact profile")
        data = {k: z.read(k) for k in m["members"]}
        for k, v in data.items():
            if sha(v) != m["members"][k]["sha256"] or len(v) != m["members"][k]["size"]:
                raise Invalid("Corrupt artifact")
        return validate(json.loads(data["model.json"])), data["index.sqlite"]


def retrieve(model, db, query, visible, k=8, *, concept_type=None, tags=None):
    raw_words = re.findall(r"[\w]+", query.lower())[:40]
    if not raw_words:
        return []
    words = [w for w in raw_words if w not in STOPWORDS] or raw_words
    blocks = {b["id"]: b for b in model["blocks"]}
    filtered_visible = set(visible)
    if concept_type:
        ct = concept_type.strip().lower()
        filtered_visible = {
            i
            for i in filtered_visible
            if str(blocks.get(i, {}).get("concept_type", "")).lower() == ct
        }
    if tags:
        wanted = {str(t).strip().lower() for t in tags if str(t).strip()}
        if wanted:
            filtered_visible = {
                i
                for i in filtered_visible
                if wanted & {str(t).lower() for t in (blocks.get(i, {}).get("tags") or [])}
            }
    if not filtered_visible:
        return []
    aliases = model.get("aliases", {})
    expanded = [
        w
        for key, v in aliases.items()
        if key.lower() in query.lower()
        for w in re.findall(r"\w+", v.lower())
        if w not in STOPWORDS
    ]
    c = sqlite3.connect(":memory:")
    try:
        c.deserialize(db)
        cols = [r[1] for r in c.execute("pragma table_info(blocks)")]
        has_okf_cols = len(cols) >= 6
        bm25_expr = (
            "bm25(blocks, 0.0, 6.0, 4.0, 5.0, 3.0, 1.0)"
            if has_okf_cols
            else "bm25(blocks)"
        )
        c.execute("create temp table allowed(id primary key)")
        c.executemany(
            "insert or ignore into allowed values (?)", [(v,) for v in filtered_visible]
        )
        lists = []
        limit = max(k * 4, 32)
        if 2 <= len(words) <= 8:
            and_hits = [
                r[0]
                for r in c.execute(
                    f"select id from blocks where blocks match ? and id in (select id from allowed) order by {bm25_expr}, id limit ?",
                    (" AND ".join('"' + w + '"' for w in words), limit),
                )
            ]
            if and_hits:
                lists.append(and_hits)
        for terms in (words, expanded):
            if terms:
                lists.append(
                    [
                        r[0]
                        for r in c.execute(
                            f"select id from blocks where blocks match ? and id in (select id from allowed) order by {bm25_expr}, id limit ?",
                            (" OR ".join('"' + w + '"' for w in terms), limit),
                        )
                    ]
                )
        word_set = set(words)
        direct = [
            i
            for i in sorted(filtered_visible)
            if i.lower() in raw_words
            or bool(
                word_set
                & {str(t).lower() for t in (blocks.get(i, {}).get("tags") or [])}
            )
        ]
        if direct:
            lists.append(direct)
        scores = {}
        for ranklist in lists:
            for rank, i in enumerate(ranklist, 1):
                scores[i] = scores.get(i, 0) + 1 / (60 + rank)
        return [
            {**blocks[i], "score": scores[i]}
            for i in sorted(scores, key=lambda i: (-scores[i], i))[:k]
        ]
    finally:
        c.close()
