import base64, io, json, os, re, sqlite3, tempfile, threading, zipfile
from collections import OrderedDict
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
from .common import BASE, canonical, sha
from .engine import validate, Invalid

ALLOWED_V1_MEMBERS = {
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

ALLOWED_V2_EXTRAS = {
    "knowledge/graph.json",
    "knowledge/okf.json",
    "language/nlu.json",
    "retrieval/reranker.json",
    "retrieval/tfidf.json",
    "retrieval/questions.json",
    "compose/answers.json",
    "compose/templates.json",
    "tests/auto.json",
    "report.json",
}

EXTRA_KEY_TO_MEMBER = {
    "graph": "knowledge/graph.json",
    "okf_docs": "knowledge/okf.json",
    "nlu": "language/nlu.json",
    "reranker": "retrieval/reranker.json",
    "tfidf": "retrieval/tfidf.json",
    "questions_by_block": "retrieval/questions.json",
    "answers": "compose/answers.json",
    "templates": "compose/templates.json",
    "auto_tests": "tests/auto.json",
    "report": "report.json",
}

# Bounded thread-safe cache of deserialized read-only SQLite FTS5 indexes keyed by sha256(db).
_DB_CACHE_LOCK = threading.Lock()
_DB_CACHE: OrderedDict[str, tuple[sqlite3.Connection, threading.Lock, bool, bool]] = OrderedDict()
_DB_CACHE_MAX = 16


def _get_cached_db(db: bytes) -> tuple[sqlite3.Connection, threading.Lock, bool, bool]:
    key = sha(db)
    with _DB_CACHE_LOCK:
        hit = _DB_CACHE.get(key)
        if hit is not None:
            _DB_CACHE.move_to_end(key)
            return hit
    c = sqlite3.connect(":memory:", check_same_thread=False)
    c.deserialize(db)
    cols = [r[1] for r in c.execute("pragma table_info(blocks)")]
    has_okf_cols = len(cols) >= 6
    has_questions_tbl = bool(
        c.execute(
            "select 1 from sqlite_master where type='table' and name='questions'"
        ).fetchone()
    )
    entry = (c, threading.Lock(), has_okf_cols, has_questions_tbl)
    with _DB_CACHE_LOCK:
        _DB_CACHE[key] = entry
        _DB_CACHE.move_to_end(key)
        while len(_DB_CACHE) > _DB_CACHE_MAX:
            _, (old_conn, old_lock, _, _) = _DB_CACHE.popitem(last=False)
            with old_lock:
                try:
                    old_conn.close()
                except Exception:
                    pass
    return entry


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
        BASE.mkdir(parents=True, exist_ok=True)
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


def public_key_b64(key=None):
    """Raw Ed25519 public key as base64: the value ``LF_PUBLIC_KEY`` and ``lkm`` accept."""
    return base64.b64encode(
        (key or public()).public_bytes(Encoding.Raw, PublicFormat.Raw)
    ).decode()


def parse_public_key(value):
    """Accept an Ed25519 public key object, raw base64, PEM text or a path to either."""
    if isinstance(value, Ed25519PublicKey):
        return value
    if isinstance(value, Path) or (
        isinstance(value, str) and "\n" not in value and len(value) < 4096 and Path(value).is_file()
    ):
        value = Path(value).read_text(encoding="utf-8")
    text = value.decode() if isinstance(value, bytes) else str(value)
    text = text.strip()
    if "BEGIN PUBLIC KEY" in text:
        from cryptography.hazmat.primitives.serialization import load_pem_public_key

        key = load_pem_public_key(text.encode())
        if not isinstance(key, Ed25519PublicKey):
            raise Invalid("Public key is not Ed25519")
        return key
    try:
        return Ed25519PublicKey.from_public_bytes(base64.b64decode(text, validate=True))
    except Exception as exc:
        raise Invalid("Public key must be raw Ed25519 base64 or PEM") from exc


STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "please", "tell", "that", "the", "their", "there", "these",
        "this", "to", "was", "we", "what", "when", "where", "which", "who",
        "why", "will", "with", "you", "your",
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
    if b.get("kind"):
        tags_list.append(str(b["kind"]))
    tags = " ".join(tags_list)
    questions = b.get("questions") or []
    summary_parts = [str(b.get("summary") or ""), str(b.get("short_answer") or "")]
    if isinstance(questions, list):
        summary_parts.extend(str(q) for q in questions)
    summary = " ".join(p for p in summary_parts if p).strip()
    return (b["id"], title, section, tags, summary, b["text"])


def index(blocks, questions_by_block=None):
    """Build deterministic SQLite FTS5 index with weighted OKF block fields + doc2query question index."""
    qmap = questions_by_block or {}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "evidence.db"
        with sqlite3.connect(p) as c:
            c.execute(
                "create virtual table blocks using fts5("
                "id UNINDEXED, title, section, tags, summary, body, "
                "tokenize='porter unicode61')"
            )
            c.execute(
                "create virtual table questions using fts5("
                "block_id UNINDEXED, question, "
                "tokenize='porter unicode61')"
            )
            sorted_blocks = sorted(blocks, key=lambda x: x["id"])
            c.executemany(
                "insert into blocks values (?,?,?,?,?,?)",
                [_block_index_row(b) for b in sorted_blocks],
            )
            q_rows = []
            for b in sorted_blocks:
                bid = b["id"]
                qs = list(
                    dict.fromkeys(
                        [*(b.get("questions") or []), *(qmap.get(bid) or [])]
                    )
                )
                for q in qs:
                    qs_clean = str(q).strip()
                    if qs_clean:
                        q_rows.append((bid, qs_clean))
            if q_rows:
                c.executemany("insert into questions values (?,?)", q_rows)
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
    front = ["---", "okf: 2", "type: domain_knowledge", "title: Domain evidence"]
    if all_tags:
        front.append("tags: [" + ", ".join(all_tags) + "]")
    front.append("---")
    sections = []
    for b in model["blocks"]:
        heading = b.get("title") or b["id"]
        lines = [f"## {heading} ({b['id']})" if heading != b["id"] else f"## {b['id']}"]
        if b.get("kind"):
            lines.append(f"- **Kind:** {b['kind']}")
        if b.get("summary"):
            lines.append(f"- **Summary:** {b['summary']}")
        if b.get("short_answer") and b["short_answer"] != b.get("summary"):
            lines.append(f"- **Answer:** {b['short_answer']}")
        if b.get("tags"):
            lines.append("- **Keywords:** " + ", ".join(str(t) for t in b["tags"]))
        lines.append("")
        lines.append(b["text"])
        sections.append("\n".join(lines))
    return ("\n".join(front) + "\n\n" + "\n\n".join(sections)).encode()


def pack(model, extras=None):
    """Compile a validated model (and optional v2 intelligence extras) into a deterministic signed .lkm archive."""
    validate(model)
    qmap = (extras or {}).get("questions_by_block")
    data = {
        "model.json": canonical(model),
        "index.sqlite": index(model["blocks"], questions_by_block=qmap),
    }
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
    is_v2 = bool(extras) or model.get("format") == "lkm/2.0"
    if extras:
        for k, member in EXTRA_KEY_TO_MEMBER.items():
            if k in extras and extras[k] is not None:
                data[member] = canonical(extras[k])

    fmt_version = "lkm/2.0" if is_v2 else "lkm/1.0"
    manifest = canonical(
        {
            "format": fmt_version,
            "compiler": "logicfoundry/2.0" if is_v2 else "logicfoundry/1.0",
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


def unpack_bundle(raw, *, verify_signature=True, public_key=None):
    """Unpack and verify a .lkm v1.0 or v2.0 archive, returning (model, index_db, extras).

    ``public_key`` overrides the platform trust root (``LF_PUBLIC_KEY`` or the
    development key) so the file can be verified on any host.
    """
    allowed_members = ALLOWED_V1_MEMBERS | ALLOWED_V2_EXTRAS
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        if (
            len(names) != len(set(names))
            or not {"model.json", "index.sqlite", "manifest.json", "signature.ed25519"}
            <= set(names)
            or not set(names) <= allowed_members
            or sum(f.file_size for f in z.infolist()) > 160 * 1024**2
        ):
            raise Invalid("Invalid bundle members or size")
        manifest = z.read("manifest.json")
        if verify_signature:
            trusted = parse_public_key(public_key) if public_key is not None else public()
            trusted.verify(z.read("signature.ed25519"), manifest)
        m = json.loads(manifest)
        if m["format"] not in ("lkm/1.0", "lkm/2.0") or set(m["members"]) != set(
            names
        ) - {"manifest.json", "signature.ed25519"}:
            raise Invalid("Unsupported artifact profile")
        data = {k: z.read(k) for k in m["members"]}
        for k, v in data.items():
            if sha(v) != m["members"][k]["sha256"] or len(v) != m["members"][k]["size"]:
                raise Invalid("Corrupt artifact")
        model = validate(json.loads(data["model.json"]))
        extras = {}
        for k, member in EXTRA_KEY_TO_MEMBER.items():
            if member in data:
                extras[k] = json.loads(data[member])
        extras["format"] = m["format"]
        return model, data["index.sqlite"], extras


def unpack(raw):
    """Backward-compatible unpack returning (model, index_db)."""
    model, db, _ = unpack_bundle(raw)
    return model, db


_MODEL_INDEX_CACHE: dict = {}
_MODEL_INDEX_LOCK = threading.Lock()


def _model_index(model):
    """Per-loaded-model lookup tables (block map, tag postings), built once.

    Keeps per-query retrieval cost independent of corpus size for large
    dataset-compiled models instead of rescanning every block on each request.
    """
    key = id(model)
    with _MODEL_INDEX_LOCK:
        hit = _MODEL_INDEX_CACHE.get(key)
        if hit is not None and hit[0] is model and hit[1]["n"] == len(model["blocks"]):
            return hit[1]
    blocks = {b["id"]: b for b in model["blocks"]}
    by_tag: dict = {}
    by_lower_id: dict = {}
    for bid, b in blocks.items():
        by_lower_id.setdefault(bid.lower(), []).append(bid)
        for t in {str(t).lower() for t in (b.get("tags") or [])}:
            by_tag.setdefault(t, []).append(bid)
    idx = {
        "n": len(model["blocks"]),
        "blocks": blocks,
        "ids": frozenset(blocks),
        "by_tag": by_tag,
        "by_lower_id": by_lower_id,
    }
    with _MODEL_INDEX_LOCK:
        if len(_MODEL_INDEX_CACHE) >= _DB_CACHE_MAX:
            _MODEL_INDEX_CACHE.pop(next(iter(_MODEL_INDEX_CACHE)))
        _MODEL_INDEX_CACHE[key] = (model, idx)
    return idx


def retrieve(
    model,
    db,
    query,
    visible,
    k=8,
    *,
    concept_type=None,
    tags=None,
    tfidf_index=None,
    reranker=None,
    graph=None,
    dialogue_act=None,
    questions_by_block=None,
    use_mmr=False,
):
    """Multi-channel CPU hybrid retrieval (BM25F + doc2query + TF-IDF + exact/tags)
    fused via RRF, with optional learned reranker, graph expansion, and MMR diversity.
    """
    raw_words = re.findall(r"[\w]+", (query or "").lower())[:40]
    if not raw_words:
        return []
    words = [w for w in raw_words if w not in STOPWORDS] or raw_words
    midx = _model_index(model)
    blocks = midx["blocks"]
    filtered_visible = set(visible) & midx["ids"]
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
    q_low = query.lower()
    # Whole-word alias matching: short domain abbreviations ("apr", "er", "cod")
    # must not fire inside unrelated words ("approve", "order", "code").
    expanded = [
        w
        for key, v in aliases.items()
        if key.strip()
        and re.search(r"(?<!\w)" + re.escape(key.lower().strip()) + r"(?!\w)", q_low)
        for w in re.findall(r"\w+", v.lower())
        if w not in STOPWORDS
    ]

    c, lock, has_okf_cols, has_questions_tbl = _get_cached_db(db)
    bm25_expr = (
        "bm25(blocks, 0.0, 6.0, 4.0, 5.0, 3.0, 1.0)"
        if has_okf_cols
        else "bm25(blocks)"
    )
    # When every block is visible (the common case) skip the per-query id filter,
    # which otherwise serializes the whole corpus into each SQL statement.
    unrestricted = len(filtered_visible) == len(midx["ids"])
    allowed_json = "[]" if unrestricted else json.dumps(sorted(filtered_visible))
    id_filter = "" if unrestricted else "and id in (select value from json_each(?)) "
    q_filter = "" if unrestricted else "and block_id in (select value from json_each(?)) "
    lists: list[list[str]] = []
    limit = max(k * 4, 32)

    def _params(match, n):
        return (match, n) if unrestricted else (match, allowed_json, n)

    with lock:
        if 2 <= len(words) <= 8:
            and_hits = [
                r[0]
                for r in c.execute(
                    f"select id from blocks where blocks match ? "
                    f"{id_filter}"
                    f"order by {bm25_expr}, id limit ?",
                    _params(" AND ".join('"' + w + '"' for w in words), limit),
                )
            ]
            if and_hits:
                lists.append(and_hits)

        for terms in (words, expanded):
            if terms:
                or_hits = [
                    r[0]
                    for r in c.execute(
                        f"select id from blocks where blocks match ? "
                        f"{id_filter}"
                        f"order by {bm25_expr}, id limit ?",
                        _params(" OR ".join('"' + w + '"' for w in terms), limit),
                    )
                ]
                if or_hits:
                    lists.append(or_hits)

        # doc2query synthetic question-to-question channel
        if has_questions_tbl and words:
            q_hits_raw = [
                r[0]
                for r in c.execute(
                    "select block_id from questions where questions match ? "
                    f"{q_filter}"
                    "order by bm25(questions), block_id limit ?",
                    _params(" OR ".join('"' + w + '"' for w in words), limit * 2),
                )
            ]
            q_hits = list(dict.fromkeys(q_hits_raw))[:limit]
            if q_hits:
                lists.append(q_hits)

    # Exact identifier, tag, and entity match channel (indexed lookups)
    direct_ids: set = set()
    for w in set(raw_words):
        direct_ids.update(midx["by_lower_id"].get(w, ()))
    for w in set(words):
        direct_ids.update(midx["by_tag"].get(w, ()))
    direct = sorted(direct_ids & filtered_visible)
    if direct:
        lists.append(direct)

    # Char+Word TF-IDF semantic cosine channel (catches paraphrases, typos, stems)
    tfidf_scores: dict[str, float] = {}
    if tfidf_index:
        from .rank import tfidf_search

        tfidf_hits = tfidf_search(tfidf_index, query, filtered_visible, limit=limit)
        if tfidf_hits:
            tfidf_scores = dict(tfidf_hits)
            lists.append([bid for bid, _ in tfidf_hits])

    rrf_scores: dict[str, float] = {}
    for ranklist in lists:
        for rank, i in enumerate(ranklist, 1):
            rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (60 + rank)

    if not rrf_scores:
        return []

    # When no learned reranker is requested, preserve clean RRF ranking
    if reranker is None:
        return [
            {**blocks[i], "score": rrf_scores[i]}
            for i in sorted(rrf_scores, key=lambda i: (-rrf_scores[i], i))[:k]
        ]

    from .rank import (
        DEFAULT_RERANK_BIAS,
        DEFAULT_RERANK_WEIGHTS,
        expand_with_graph,
        extract_rerank_features,
        mmr_select,
        score_features,
    )

    weights = reranker.get("weights") or DEFAULT_RERANK_WEIGHTS
    bias = float(reranker.get("bias", DEFAULT_RERANK_BIAS))
    max_rrf = max(rrf_scores.values()) or 1.0
    qmap = questions_by_block or {}

    pool = sorted(rrf_scores, key=lambda i: (-rrf_scores[i], i))[: max(k * 3, 16)]
    reranked: list[dict[str, Any]] = []
    for bid in pool:
        feats = extract_rerank_features(
            query,
            blocks[bid],
            rrf_norm=rrf_scores[bid] / max_rrf,
            tfidf_cos=tfidf_scores.get(bid, 0.0),
            dialogue_act=dialogue_act,
            questions=qmap.get(bid),
        )
        rscore = score_features(feats, weights, bias)
        reranked.append(
            {
                **blocks[bid],
                "score": rscore,
                "rerank_score": rscore,
                "rrf_score": round(rrf_scores[bid], 5),
                "features": feats,
            }
        )

    reranked.sort(key=lambda x: (-x["rerank_score"], -x["rrf_score"], x["id"]))
    if graph:
        reranked = expand_with_graph(
            reranked, blocks, filtered_visible, graph, max_extra=2
        )
    if use_mmr:
        reranked = mmr_select(reranked, k=k)
    return reranked[:k]
