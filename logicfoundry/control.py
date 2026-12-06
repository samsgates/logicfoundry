import copy, io, os, re, time
from fastapi import APIRouter, Request, UploadFile, File, Form, Response
from .storage import *
from .access import principal, permit, scope, object_for, itemlist, visible, all_visible
from .engine import validate, evaluate, Invalid
from .artifact import unpack
from .jobs import enqueue
from .packs import empty
from .domains import PROFILES, validate_domain
from .datasets import DATASET_EXTENSIONS, max_upload_bytes

r = APIRouter(prefix="/lkm/v1")


def write(p):
    permit(p, "author")


def record(req, k, body):
    p = principal(req)
    scope(p, body["project"])
    return put(p["tenant"], k, body)


def clean_slug(s):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", s):
        fail(422, "Use a lowercase slug")
    return s


def model_for(p, id):
    return object_for(p, "models", id)


def checked_draft(p, id):
    m = model_for(p, id)
    if not all_visible(p, id, m["draft"]["blocks"]):
        fail(403, "Draft contains restricted material")
    return m


def public_model(m):
    return {
        k: v
        for k, v in m.items()
        if k not in ("draft", "approval", "compiled")
    }


def _domain_or_422(value) -> str:
    try:
        return validate_domain(value)
    except ValueError as e:
        fail(422, str(e))


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:60]
    if not s or not s[0].isalpha():
        s = "m-" + (s or "model")
    return s[:62]


def _apply_source_into_draft(d: dict, s: dict) -> dict:
    """Apply a single ready source's OKF blocks & candidates into draft dict cleanly."""
    sid = s["id"]
    prev_source_ids = {b["id"] for b in d["blocks"] if b.get("source") == sid}
    if prev_source_ids:
        d["blocks"] = [b for b in d["blocks"] if b["id"] not in prev_source_ids]
        d["rules"] = [
            r
            for r in d["rules"]
            if not (set(r.get("evidence_ids", [])) & prev_source_ids)
        ]
        d["issues"] = [
            iss for iss in d["issues"] if iss.get("block") not in prev_source_ids
        ]
        d["goals"] = {
            gk: gv
            for gk, gv in d["goals"].items()
            if not (set(gv.get("evidence", [])) & prev_source_ids)
        }
    v = s.get("candidates") or {
        "fields": {},
        "goals": {},
        "rules": [],
        "issues": [],
    }
    existing_block_ids = {b["id"] for b in d["blocks"]}
    for b in s.get("blocks") or []:
        if b["id"] not in existing_block_ids:
            d["blocks"].append(b)
            existing_block_ids.add(b["id"])
    existing_rule_ids = {r["rule_id"] for r in d["rules"]}
    for r in v.get("rules") or []:
        rid = r["rule_id"]
        if rid in existing_rule_ids:
            n = 2
            while f"{rid}_{n}" in existing_rule_ids:
                n += 1
            r = {**r, "rule_id": f"{rid}_{n}"}
        existing_rule_ids.add(r["rule_id"])
        d["rules"].append(r)
    d["issues"] += v.get("issues") or []
    d["fields"].update(v.get("fields") or {})
    d["goals"].update(v.get("goals") or {})
    if v.get("aliases"):
        d.setdefault("aliases", {}).update(v["aliases"])
    if v.get("entities"):
        existing_ents = {e["id"]: e for e in d.get("entities") or [] if e.get("id")}
        for ent in v["entities"]:
            if ent.get("id"):
                existing_ents[ent["id"]] = ent
        d["entities"] = list(existing_ents.values())
    return d


@r.get("/workspace")
def workspace(req: Request):
    p = principal(req)
    return {
        "projects": itemlist(p, "projects"),
        "models": [public_model(m) for m in itemlist(p, "models")],
        "builds": [
            {k: v for k, v in b.items() if k != "report"} for b in itemlist(p, "builds")
        ],
        "deployments": itemlist(p, "aliases"),
        "jobs": [
            {k: j.get(k) for k in ("id", "type", "status", "created_at", "error")}
            for j in itemlist(p, "jobs")[:50]
        ],
    }


@r.get("/domains")
def domains(req: Request):
    """Enterprise domain profiles a model can adopt (terminology, redaction, escalation, disclaimer)."""
    principal(req)
    return [prof.public() for prof in PROFILES.values()]


@r.post("/projects", status_code=201)
def project(req: Request, b: dict):
    p = principal(req)
    write(p)
    i = clean_slug(b.get("slug", ""))
    scope(p, i)
    return put(
        p["tenant"],
        "projects",
        {"name": str(b["name"])[:120], "owner": p["actor"], "language": "en"},
        i,
    )


@r.post("/models", status_code=201)
def model(req: Request, b: dict):
    p = principal(req)
    write(p)
    project = object_for(p, "projects", b["project"])
    i = clean_slug(b["slug"])
    return public_model(
        put(
            p["tenant"],
            "models",
            {
                "name": b["name"],
                "project": project["id"],
                "draft": empty(),
                "author": p["actor"],
                "approval": None,
            },
            i,
        )
    )


@r.post("/quick-models", status_code=201)
def quick_model(req: Request, b: dict):
    """Step 1: Create (or reuse) a project and model in a single call, defaulting to Simple mode."""
    p = principal(req)
    write(p)
    name = str(b.get("name") or "").strip()[:120]
    if not name:
        fail(422, "Provide a model name")
    mid = clean_slug(b.get("slug") or _slugify(name))
    proj_id = b.get("project")
    workflow_mode = b.get("workflow_mode", "simple")
    if workflow_mode not in ("simple", "governed"):
        fail(422, "workflow_mode must be 'simple' or 'governed'")
    if proj_id:
        proj = get(p["tenant"], "projects", proj_id, True)
        if proj:
            scope(p, proj["id"])
        else:
            proj_slug = clean_slug(proj_id)
            scope(p, proj_slug)
            proj = put(
                p["tenant"],
                "projects",
                {
                    "name": str(b.get("project_name") or name)[:120],
                    "owner": p["actor"],
                    "language": "en",
                    "workflow_mode": workflow_mode,
                },
                proj_slug,
            )
    else:
        proj_slug = clean_slug(_slugify(b.get("project_name") or name))
        scope(p, proj_slug)
        proj = get(p["tenant"], "projects", proj_slug, True)
        if not proj:
            proj = put(
                p["tenant"],
                "projects",
                {
                    "name": str(b.get("project_name") or name)[:120],
                    "owner": p["actor"],
                    "language": "en",
                    "workflow_mode": workflow_mode,
                },
                proj_slug,
            )
    sample_qs = [
        str(q).strip()
        for q in (b.get("sample_questions") or [])
        if isinstance(q, str) and q.strip()
    ][:20]
    domain = _domain_or_422(b.get("domain"))
    draft = empty()
    draft["domain"] = domain
    created = put(
        p["tenant"],
        "models",
        {
            "name": name,
            "description": str(b.get("description") or "").strip()[:400],
            "project": proj["id"],
            "workflow_mode": workflow_mode,
            "sample_questions": sample_qs,
            "domain": domain,
            "draft": draft,
            "author": p["actor"],
            "approval": None,
        },
        mid,
    )
    audit(p["tenant"], p["actor"], "model.quick_create", mid)
    return {"project": proj, "model": public_model(created)}


@r.patch("/models/{mid}/settings")
def model_settings(mid: str, req: Request, b: dict):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    updates = {}
    if "workflow_mode" in b:
        if b["workflow_mode"] not in ("simple", "governed"):
            fail(422, "workflow_mode must be 'simple' or 'governed'")
        updates["workflow_mode"] = b["workflow_mode"]
    if "name" in b and str(b["name"]).strip():
        updates["name"] = str(b["name"]).strip()[:120]
    if "description" in b:
        updates["description"] = str(b["description"] or "").strip()[:400]
    if "sample_questions" in b and isinstance(b["sample_questions"], list):
        updates["sample_questions"] = [
            str(q).strip() for q in b["sample_questions"] if isinstance(q, str) and q.strip()
        ][:20]
    if "domain" in b:
        # The profile is part of the approved snapshot, so a change re-requires review.
        domain = _domain_or_422(b["domain"])
        updates["domain"] = domain
        if m["draft"].get("domain", "general") != domain:
            updates["draft"] = {**m["draft"], "domain": domain}
            updates["approval"] = None
    return public_model(put(p["tenant"], "models", {**m, **updates}, mid, m["rev"]))


@r.get("/models/{mid}/draft")
def draft(mid: str, req: Request, res: Response):
    m = checked_draft(principal(req), mid)
    res.headers["ETag"] = str(m["rev"])
    return m


@r.patch("/models/{mid}/draft")
def edit(mid: str, req: Request, b: dict):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    if req.headers.get("if-match", "").strip('"') != str(m["rev"]):
        fail(409, "Refresh draft revision")
    d = b.get("draft", b)
    for key in ("fields", "goals", "rules", "blocks", "examples", "tools", "issues"):
        if key not in d:
            fail(422, "Missing draft field " + key)
    if "domain" in d:
        d = {**d, "domain": _domain_or_422(d["domain"])}
    elif m["draft"].get("domain"):
        # Editors that predate domain profiles must not silently drop the setting.
        d = {**d, "domain": m["draft"]["domain"]}
    return put(
        p["tenant"],
        "models",
        {**m, "draft": d, "approval": None, "author": p["actor"]},
        mid,
        m["rev"],
    )


@r.post("/models/{mid}/sources", status_code=202)
async def upload(mid: str, req: Request, file: UploadFile = File(...)):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    name = file.filename or ""
    ext = os.path.splitext(name)[1].lower()
    if not re.search(r"\.(pdf|docx?|md|txt)$", name, re.I) and ext not in DATASET_EXTENSIONS:
        fail(
            422,
            "Unsupported format. Use PDF, DOC, DOCX, Markdown or text documents, "
            "or a dataset (" + ", ".join(sorted(DATASET_EXTENSIONS)) + ")",
        )
    limit = max_upload_bytes(name)
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > limit:
            fail(413, f"File exceeds {limit // 1024**2} MiB")
    from .importers import create_source

    return create_source(p["tenant"], m, name, bytes(data), p["actor"])


@r.get("/models/{mid}/sources")
def sources(mid: str, req: Request):
    p = principal(req)
    model_for(p, mid)
    return current_sources(p, mid)


def current_sources(p, mid):
    """A model's current sources. Removed sources stay stored for audit and for
    builds that still cite them, but no longer take part in compiling."""
    out = [
        s for s in itemlist(p, "sources") if s["model"] == mid and not s.get("removed")
    ]
    newer = {
        s["previous_version"]: s["id"]
        for s in out
        if s.get("previous_version") and s.get("status") == "ready"
    }
    return [{**s, "replaced_by": newer[s["id"]]} if s["id"] in newer else s for s in out]


def _remove_source_from_draft(d: dict, sid: str) -> dict:
    """Drop a source's blocks and every rule, goal, issue and example that cites them."""
    ids = {b["id"] for b in d["blocks"] if b.get("source") == sid}
    if not ids:
        return d
    d["blocks"] = [b for b in d["blocks"] if b["id"] not in ids]
    d["rules"] = [r for r in d["rules"] if not (set(r.get("evidence_ids", [])) & ids)]
    kept_rules = {r["rule_id"] for r in d["rules"]}
    for r in d["rules"]:
        if r.get("required_rule_family"):
            r["required_rule_family"] = [x for x in r["required_rule_family"] if x in kept_rules]
    d["issues"] = [
        i for i in d["issues"] if i.get("block") not in ids and not (set(i.get("blocks") or []) & ids)
    ]
    goals_with_rules = {r["goal"] for r in d["rules"]}
    d["goals"] = {
        gk: gv
        for gk, gv in d["goals"].items()
        if not (set(gv.get("evidence", [])) & ids)
        and (gv.get("kind", "decision") != "decision" or gk in goals_with_rules)
    }
    d["examples"] = [e for e in d.get("examples") or [] if e.get("goal") in d["goals"]]
    rel = d.get("relations")
    if isinstance(rel, dict):
        for key in ("facts", "rules"):
            if isinstance(rel.get(key), list):
                rel[key] = [x for x in rel[key] if not (set(x.get("evidence_ids", [])) & ids)]
    return d


@r.delete("/sources/{sid}")
def remove_source(sid: str, req: Request):
    """Remove a knowledge source from its model's draft. Recompile and rebuild to ship it."""
    p = principal(req)
    write(p)
    s = object_for(p, "sources", sid)
    if s.get("removed"):
        fail(404, "Resource unavailable")
    m = checked_draft(p, s["model"])
    d = _remove_source_from_draft(copy.deepcopy(m["draft"]), sid)
    with tx(p["tenant"]):
        put(p["tenant"], "sources", {**s, "removed": True, "removed_at": time.time(), "removed_by": p["actor"]}, sid, s["rev"])
        updated = put(
            p["tenant"],
            "models",
            {**m, "draft": d, "approval": None, "author": p["actor"]},
            m["id"],
            m["rev"],
        )
    audit(p["tenant"], p["actor"], "source.removed", sid)
    return {
        "removed": sid,
        "model": public_model(updated),
        "blocks": len(d["blocks"]),
        "rules": len(d["rules"]),
    }


@r.post("/models/{mid}/imports", status_code=202)
def import_dataset(mid: str, req: Request, b: dict):
    """Import a dataset from Hugging Face or a direct HTTPS link in the background."""
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    from .importers import check_url, parse_hf_ref

    provider = b.get("provider")
    inputs = {"model": mid, "project": m["project"], "provider": provider}
    try:
        if provider == "huggingface":
            repo, path = parse_hf_ref(str(b.get("dataset") or ""))
            inputs.update(
                dataset=repo,
                file=(str(b["file"]) if b.get("file") else path),
                config=(str(b["config"]) if b.get("config") else None),
                split=(str(b["split"]) if b.get("split") else None),
                max_rows=max(1, min(int(b.get("max_rows") or 20000), 200000)),
            )
        elif provider == "url":
            inputs["url"] = check_url(str(b.get("url") or ""))
        else:
            fail(422, "provider must be 'huggingface' or 'url'")
    except (Invalid, ValueError) as e:
        fail(422, str(e))
    j = enqueue(p["tenant"], "import", inputs, p["actor"])
    audit(p["tenant"], p["actor"], "source.import_requested", j["id"])
    return {"job": j["id"], "status": j["status"]}


@r.get("/imports/huggingface")
def inspect_huggingface(req: Request, dataset: str):
    """List a Hugging Face dataset's importable files and splits."""
    p = principal(req)
    write(p)
    from .importers import hf_inspect

    try:
        return hf_inspect(dataset)
    except Invalid as e:
        fail(422, str(e))
    except httpx_errors() as e:
        fail(502, "Could not reach Hugging Face: " + type(e).__name__)


def httpx_errors():
    import httpx

    return (httpx.HTTPError,)


def _dataset_source(p, sid):
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid) or s.get("removed"):
        fail(404, "Resource unavailable")
    from .datasets import is_dataset

    if not is_dataset(s["name"]):
        fail(409, "Only dataset sources have a column structure")
    return s


@r.get("/sources/{sid}/structure")
def source_structure(sid: str, req: Request):
    """How the dataset was understood: columns, samples and the column mapping in use."""
    p = principal(req)
    s = _dataset_source(p, sid)
    prof = s.get("dataset_profile")
    if not prof or prof.get("error"):
        from .datasets import resolve_mapping

        try:
            prof = resolve_mapping(s["name"], readblob(p["tenant"], s["blob"]), override=s.get("dataset_mapping_override"), use_llm=False)
        except Invalid as e:
            fail(422, str(e))
    return {**prof, "override": s.get("dataset_mapping_override")}


@r.post("/sources/{sid}/structure/suggest")
def suggest_structure(sid: str, req: Request):
    """Ask DeepSeek which columns are the question, answer, category… (not saved)."""
    p = principal(req)
    write(p)
    s = _dataset_source(p, sid)
    from .datasets import profile_dataset, suggest_mapping_llm
    from .okf import deepseek_enabled

    if not deepseek_enabled():
        fail(400, "DEEPSEEK_API_KEY is not configured on the server")
    try:
        prof = profile_dataset(s["name"], readblob(p["tenant"], s["blob"]))
        return {**prof, **suggest_mapping_llm(prof)}
    except Invalid as e:
        fail(422, str(e))
    except Exception as e:
        fail(502, "DeepSeek mapping failed: " + str(e)[:200])


@r.put("/sources/{sid}/structure", status_code=202)
def set_structure(sid: str, req: Request, b: dict):
    """Confirm or correct the column mapping, then convert the dataset again."""
    p = principal(req)
    write(p)
    s = _dataset_source(p, sid)
    from .datasets import profile_dataset, validate_mapping

    mapping = b.get("mapping")
    if mapping is None:
        override = None
    else:
        try:
            cols = [c["name"] for c in profile_dataset(s["name"], readblob(p["tenant"], s["blob"]))["columns"]]
            override = validate_mapping(mapping, cols)
        except Invalid as e:
            fail(422, str(e))
    t = p["tenant"]
    with tx(t):
        j = enqueue(t, "convert", {"source": sid, "project": s["project"], "model": s["model"]}, p["actor"])
        put(
            t,
            "sources",
            {**s, "dataset_mapping_override": override, "status": "processing", "error": None, "job": j["id"]},
            sid,
            s["rev"],
        )
    return {"source": sid, "job": j["id"], "mapping": override}


@r.get("/sources/{sid}/original")
def original(sid: str, req: Request):
    p = principal(req)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    return Response(
        readblob(p["tenant"], s["blob"]),
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment"},
    )


@r.get("/sources/{sid}/okf")
def source_okf(sid: str, req: Request):
    p = principal(req)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    md = s.get("okf_markdown")
    if not md:
        total = ((s.get("okf_json") or {}).get("sections_total"))
        if total:
            fail(
                404,
                f"This dataset compiled into {total} sections, too many to edit as one OKF "
                "document. Fix the dataset and upload it again, or export the built model.",
            )
        fail(404, "OKF document not generated for this source")
    stem = re.sub(r"\.[^.]+$", "", s["name"])
    return Response(
        md.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}.okf.md"'},
    )


@r.put("/sources/{sid}/okf")
def update_source_okf(sid: str, req: Request, b: dict):
    """Step 2: Save user-edited OKF Markdown, re-parse, re-anchor, re-verify fidelity & extract candidates."""
    p = principal(req)
    write(p)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    md_text = str(b.get("okf_markdown") or "")
    if not md_text.strip():
        fail(422, "OKF Markdown cannot be empty")
    from .okf import anchor_blocks, okf_candidates, parse_okf, verify_okf_fidelity

    meta, okf_blocks = parse_okf(md_text, source_name=s["name"])
    raw_blocks = s.get("raw_blocks") or []
    okf_blocks = anchor_blocks(okf_blocks, raw_blocks)
    verification = verify_okf_fidelity(okf_blocks, raw_blocks)
    for blk in okf_blocks:
        blk.update(id=s["id"] + "-" + blk["id"], source=s["id"])
    data = okf_candidates(meta, okf_blocks, raw_blocks)
    updated = put(
        p["tenant"],
        "sources",
        {
            **s,
            "status": "ready",
            "error": None,
            "okf_error": None,
            "okf_markdown": md_text,
            "okf_meta": meta,
            "okf_provider": "edited",
            "blocks": okf_blocks,
            "candidates": data,
            "verification": verification,
        },
        s["id"],
        s["rev"],
    )
    audit(p["tenant"], p["actor"], "source.okf_edited", sid)
    return updated


@r.post("/sources/{sid}/convert-okf", status_code=202)
def convert_source_okf(sid: str, req: Request):
    p = principal(req)
    write(p)
    s = object_for(p, "sources", sid)
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    from .okf import deepseek_enabled
    from .datasets import is_dataset

    dataset = is_dataset(s["name"])
    if not dataset and not deepseek_enabled():
        fail(400, "DEEPSEEK_API_KEY is not configured on the server")
    t = p["tenant"]
    with tx(t):
        j = enqueue(
            t,
            "convert",
            {
                "source": s["id"],
                "project": s["project"],
                "model": s["model"],
                # Datasets always convert in Python; DeepSeek, when configured,
                # only re-checks which columns hold the question and answer.
                **({"use_llm": deepseek_enabled()} if dataset else {"force_okf": True}),
            },
            p["actor"],
        )
        put(
            t,
            "sources",
            {**s, "status": "processing", "error": None, "okf_error": None, "job": j["id"]},
            s["id"],
            s["rev"],
        )
        return {"source": s["id"], "job": j["id"]}


@r.get("/okf/status")
def okf_status(req: Request):
    principal(req)
    from .okf import deepseek_enabled, deepseek_model

    return {
        "deepseek_configured": deepseek_enabled(),
        "model": deepseek_model(),
    }


@r.get("/signing-key")
def signing_key_endpoint(req: Request):
    """Public half of the key that signs exported .lkm files.

    Give it to the `lkm` library (LKM_PUBLIC_KEY / --public-key) so a host
    outside the platform can verify that a .lkm file came from this workspace.
    """
    principal(req)
    from .artifact import public_key_b64

    return {
        "algorithm": "ed25519",
        "public_key": public_key_b64(),
        "key_id": os.getenv("LF_KEY_ID", "default"),
        "environment_variable": "LKM_PUBLIC_KEY",
        "development_key": not os.getenv("LF_PUBLIC_KEY"),
    }


@r.get("/thinking/status")
def thinking_status_endpoint(req: Request):
    principal(req)
    from .thinking import ENGINE

    return ENGINE.status()


@r.post("/thinking/start")
def thinking_start_endpoint(req: Request):
    p = principal(req)
    permit(p, "admin", "operator", "author")
    from .thinking import start_thinking_server

    try:
        return start_thinking_server(auto_download=False)
    except Exception as e:
        fail(503, str(e))


@r.post("/thinking/test")
def thinking_test_endpoint(req: Request):
    principal(req)
    from .thinking import ENGINE

    return ENGINE.benchmark()


@r.patch("/sources/{sid}")
def permissions(sid: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "admin")
    s = object_for(p, "sources", sid)
    return put(
        p["tenant"],
        "sources",
        {
            **s,
            **{k: b[k] for k in ("retired", "readers", "legal_hold") if k in b},
            **({"retired_at": time.time()} if b.get("retired") else {}),
        },
        sid,
        s["rev"],
    )


@r.post("/sources/{sid}/apply")
def apply_source(sid: str, req: Request):
    p = principal(req)
    write(p)
    s = object_for(p, "sources", sid)
    m = checked_draft(p, s["model"])
    if not visible(p, s["model"], sid):
        fail(404, "Resource unavailable")
    if s["status"] != "ready":
        fail(409, "Source is still processing")
    d = copy.deepcopy(m["draft"])
    existing_for_source = [b for b in d["blocks"] if b.get("source") == sid]
    if existing_for_source and existing_for_source == s.get("blocks"):
        return m
    d = _apply_source_into_draft(d, s)
    from .window_template import infer_window

    derived = infer_window(d["blocks"])
    if derived:
        new_ids = {r["rule_id"] for r in derived["rules"]}
        d["rules"] = [r for r in d["rules"] if r["rule_id"] not in new_ids] + derived[
            "rules"
        ]
        for key, spec in derived["fields"].items():
            d["fields"].setdefault(key, spec)
        d["goals"].update(derived["goals"])
    return put(
        p["tenant"],
        "models",
        {**m, "draft": d, "author": p["actor"], "approval": None},
        m["id"],
        m["rev"],
    )


@r.post("/models/{mid}/compile")
def compile_model(mid: str, req: Request, b: dict | None = None):
    """Step 3: Compile all ready OKF sources into draft + Knowledge Compiler + Teacher pass + report."""
    p = principal(req)
    write(p)
    body = b or {}
    m = checked_draft(p, mid)
    all_sources = current_sources(p, mid)
    # A re-uploaded file replaces its earlier version once the new one is ready.
    replaced = {
        s["previous_version"]
        for s in all_sources
        if s.get("previous_version") and s.get("status") == "ready"
    }
    model_sources = [s for s in all_sources if s["id"] not in replaced]
    ready_sources = [s for s in model_sources if s.get("status") == "ready"]
    pending_sources = [
        {"id": s["id"], "name": s["name"], "status": s.get("status"), "error": s.get("okf_error") or s.get("error")}
        for s in model_sources
        if s.get("status") != "ready"
    ]
    d = copy.deepcopy(m["draft"])
    for sid in replaced:
        d = _remove_source_from_draft(d, sid)
    rule_templates: dict[str, str] = {}
    fidelity_warnings: list[dict] = []

    for s in ready_sources:
        d = _apply_source_into_draft(d, s)
        for rid, tpl in ((s.get("candidates") or {}).get("rule_templates") or {}).items():
            rule_templates[rid] = tpl
        ver = s.get("verification") or {}
        for w in ver.get("fidelity_warnings") or []:
            fidelity_warnings.append({**w, "source": s["name"], "source_id": s["id"]})

    from .window_template import infer_window
    from .teacher import compile_knowledge

    derived = infer_window(d["blocks"])
    if derived:
        new_ids = {r["rule_id"] for r in derived["rules"]}
        d["rules"] = [r for r in d["rules"] if r["rule_id"] not in new_ids] + derived[
            "rules"
        ]
        for key, spec in derived["fields"].items():
            d["fields"].setdefault(key, spec)
        d["goals"].update(derived["goals"])

    simple = m.get("workflow_mode", "simple") == "simple"
    auto_approve = body.get("auto_approve_passages", simple)
    warn_blocks = {w.get("section_id") for w in fidelity_warnings}
    if auto_approve:
        for blk in d["blocks"]:
            if blk.get("disposition", "unreviewed") == "unreviewed":
                blk["disposition"] = "approved"

    use_teacher = bool(body.get("use_deepseek_teacher", False))
    compiled = compile_knowledge(
        d,
        use_deepseek=use_teacher,
        cache_dir=BASE / "okf-cache",
        existing_rule_templates=rule_templates,
    )

    total_blocks = len(d["blocks"])
    anchored_blocks = sum(1 for blk in d["blocks"] if blk.get("anchored", True))
    approved_blocks = sum(
        1
        for blk in d["blocks"]
        if blk.get("disposition") in ("approved", "illustrative", "reference", "excluded")
    )
    compile_report = {
        **compiled["stats"],
        "sources_total": len(model_sources),
        "sources_compiled": len(ready_sources),
        "sources_replaced": len(replaced),
        "sources_pending": pending_sources,
        "teacher_status": compiled["teacher_status"],
        "grounded_pct": round(100.0 * anchored_blocks / max(1, total_blocks), 1),
        "coverage_pct": round(100.0 * approved_blocks / max(1, total_blocks), 1),
        "warnings": [
            *fidelity_warnings,
            *[
                {"section_id": iss.get("block"), "reason": iss.get("message", "Issue")}
                for iss in d.get("issues") or []
            ],
        ],
        "compiled_at": time.time(),
    }

    updated = put(
        p["tenant"],
        "models",
        {
            **m,
            "draft": d,
            "compiled": compiled,
            "compile_report": compile_report,
            "author": p["actor"],
            "approval": None,
        },
        mid,
        m["rev"],
    )
    audit(p["tenant"], p["actor"], "model.compile", mid)
    return {
        "model": public_model(updated),
        "draft_rev": updated["rev"],
        "report": compile_report,
    }


@r.post("/models/{mid}/quick-build", status_code=202)
def quick_build(mid: str, req: Request, b: dict | None = None):
    """Step 4: One-click build for Simple mode — auto-approves, trains CPU NLU/Reranker, packs .lkm v2 & publishes :preview."""
    p = principal(req)
    permit(p, "author", "operator", "reviewer")
    body = b or {}
    m = checked_draft(p, mid)
    d = copy.deepcopy(m["draft"])
    simple = m.get("workflow_mode", "simple") == "simple"

    if not d.get("blocks"):
        fail(409, "Add and compile at least one knowledge source before building")

    if simple:
        for blk in d["blocks"]:
            if blk.get("disposition") not in ("approved", "illustrative", "reference", "excluded"):
                blk["disposition"] = "approved"
        validate(d)
        digest = sha(canonical(d))
        approval = {
            "digest": digest,
            "actor": p["actor"],
            "reason": "Auto-approved in Simple mode",
            "approved": True,
        }
        m = put(
            p["tenant"],
            "models",
            {**m, "draft": d, "approval": approval},
            mid,
            m["rev"],
        )
    else:
        approval = m.get("approval") or {}
        digest = sha(canonical(m["draft"]))
        if not approval.get("approved") or approval["digest"] != digest:
            fail(409, "Governed mode requires reviewer approval before building")

    okf_docs = {
        s["name"]: s["okf_markdown"]
        for s in current_sources(p, mid)
        if s.get("okf_markdown")
    }
    inputs = {
        "model": m["id"],
        "project": m["project"],
        "snapshot": m["draft"],
        "draft_hash": digest,
        "reviewer": (m.get("approval") or {}).get("actor", p["actor"]),
        "compiled": m.get("compiled"),
        "okf_docs": okf_docs,
        "auto_preview": bool(body.get("auto_preview", True)),
        "simple_mode": simple,
    }
    j = enqueue(p["tenant"], "build", inputs, p["actor"])
    return {
        "id": j["id"],
        "status": j["status"],
        "preview_alias": f"{mid}:preview",
    }


@r.post("/models/{mid}/feedback", status_code=201)
def record_feedback(mid: str, req: Request, b: dict):
    """Step 5: Save Playground thumbs-up/down turn as feedback & optional eval test case."""
    p = principal(req)
    m = checked_draft(p, mid)
    rating = str(b.get("rating") or "up").lower()
    if rating not in ("up", "down"):
        fail(422, "rating must be 'up' or 'down'")
    query = str(b.get("query") or "").strip()
    if not query:
        fail(422, "query is required")
    rec = put(
        p["tenant"],
        "feedback",
        {
            "model": mid,
            "project": m["project"],
            "actor": p["actor"],
            "query": query,
            "answer": str(b.get("answer") or "")[:2000],
            "goal": b.get("goal"),
            "citations": list(b.get("citations") or []),
            "facts": b.get("facts") or {},
            "rating": rating,
            "note": str(b.get("note") or "")[:400],
        },
    )
    added_example = False
    if (
        rating == "up"
        and p["role"] in ("author", "admin", "reviewer")
        and b.get("goal")
        and b.get("goal") in m["draft"]["goals"]
        and b.get("output") is not None
    ):
        d = copy.deepcopy(m["draft"])
        example = {
            "goal": b["goal"],
            "facts": b.get("facts") or {},
            "status": "answered",
            "output": b["output"],
            **({"citations": b["citations"]} if b.get("citations") else {}),
        }
        if example not in d["examples"]:
            d["examples"].append(example)
            put(p["tenant"], "models", {**m, "draft": d}, mid, m["rev"])
            added_example = True
    return {"id": rec["id"], "saved": True, "added_example": added_example}


@r.get("/models/{mid}/export-okf")
def export_okf_bundle(mid: str, req: Request):
    """Step 6: Export all OKF Markdown documents and compiled concept graph as a clean ZIP."""
    import zipfile

    p = principal(req)
    permit(p, "author", "reviewer", "operator")
    m = checked_draft(p, mid)
    model_sources = current_sources(p, mid)
    buf = io.BytesIO()
    manifest = {"model": mid, "name": m["name"], "files": []}
    with zipfile.ZipFile(buf, "w") as z:
        for s in sorted(model_sources, key=lambda x: x["name"]):
            if s.get("okf_markdown"):
                stem = re.sub(r"[^A-Za-z0-9._-]+", "_", re.sub(r"\.[^.]+$", "", s["name"]))
                fname = f"sources/{stem}.okf.md"
                z.writestr(
                    zipfile.ZipInfo(fname, date_time=(1980, 1, 1, 0, 0, 0)),
                    s["okf_markdown"].encode("utf-8"),
                )
                manifest["files"].append(fname)
        from .artifact import _render_domain_okf

        if m["draft"].get("blocks"):
            z.writestr(
                zipfile.ZipInfo("domain.okf.md", date_time=(1980, 1, 1, 0, 0, 0)),
                _render_domain_okf(m["draft"]),
            )
            manifest["files"].append("domain.okf.md")
        if m.get("compiled"):
            z.writestr(
                zipfile.ZipInfo("knowledge_graph.json", date_time=(1980, 1, 1, 0, 0, 0)),
                canonical(m["compiled"].get("graph") or {}),
            )
            manifest["files"].append("knowledge_graph.json")
        z.writestr(
            zipfile.ZipInfo("manifest.json", date_time=(1980, 1, 1, 0, 0, 0)),
            canonical(manifest),
        )
    return Response(
        buf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{mid}-okf.zip"'
        },
    )


@r.post("/models/{mid}/reviews")
def review(mid: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "reviewer")
    m = checked_draft(p, mid)
    d = m["draft"]
    digest = sha(canonical(d))
    if b.get("digest", digest) != digest or b.get("revision") != m["rev"]:
        fail(409, "Review revision changed")
    if p["actor"] == m.get("author"):
        fail(403, "A distinct reviewer is required")
    if b.get("approve", True):
        if d["issues"]:
            fail(409, "Resolve outstanding dependencies")
        validate(d)
        if not d["goals"]:
            fail(409, "Define at least one goal")
        if any(
            v.get("disposition")
            not in ("approved", "illustrative", "reference", "excluded")
            for v in d["blocks"]
        ):
            fail(409, "Classify all source passages")
    approval = {
        "digest": digest,
        "actor": p["actor"],
        "reason": b.get("reason", ""),
        "approved": b.get("approve", True),
    }
    with tx(p["tenant"]):
        put(
            p["tenant"],
            "reviews",
            {
                **approval,
                "model": mid,
                "project": m["project"],
                "draft_revision": m["rev"],
                "snapshot_blob": blob(p["tenant"], canonical(d)),
            },
        )
        audit(p["tenant"], p["actor"], "model.review", mid)
        return public_model(
            put(p["tenant"], "models", {**m, "approval": approval}, mid, m["rev"])
        )


@r.post("/builds", status_code=202)
def build(req: Request, b: dict):
    p = principal(req)
    permit(p, "author", "operator", "reviewer")
    m = checked_draft(p, b["model"])
    approval = m.get("approval") or {}
    digest = sha(canonical(m["draft"]))
    if not approval.get("approved") or approval["digest"] != digest:
        fail(409, "Approve this draft before building")
    key = req.headers.get("Idempotency-Key")
    a = {
        "model": m["id"],
        "project": m["project"],
        "snapshot": m["draft"],
        "draft_hash": digest,
        "reviewer": approval["actor"],
        "compiled": m.get("compiled"),
    }
    with tx(p["tenant"]):
        cache = sha((p["actor"] + "|build|" + str(key)).encode())
        old = get(p["tenant"], "idem", cache, True) if key else None
        if old:
            if old["hash"] != digest:
                fail(409, "Idempotency key reused")
            return {
                "id": old["job"],
                "status": get(p["tenant"], "jobs", old["job"])["status"],
            }
        j = enqueue(p["tenant"], "build", a, p["actor"])
        if key:
            put(p["tenant"], "idem", {"hash": digest, "job": j["id"]}, cache)
        return {"id": j["id"], "status": j["status"]}


@r.get("/jobs/{jid}")
def job(jid: str, req: Request):
    p = principal(req)
    j = object_for(p, "jobs", jid)
    out = {
        k: j.get(k) for k in ("id", "status", "type", "attempts", "error", "created_at")
    }
    if j.get("status") == "succeeded" and isinstance(j.get("result"), dict):
        res = j["result"]
        if res.get("scorecard"):
            out["scorecard"] = res["scorecard"]
        if res.get("digest"):
            out["digest"] = res["digest"]
        if res.get("source_status"):
            out["source_status"] = res["source_status"]
        if res.get("okf_error"):
            out["okf_error"] = res["okf_error"]
        if res.get("verification"):
            out["verification"] = res["verification"]
        if j.get("type") == "import":
            out["result"] = {
                k: res.get(k) for k in ("source", "job", "name", "size", "origin", "duplicate")
            }
    return out


@r.post("/jobs/{jid}/cancel")
def cancel(jid: str, req: Request):
    p = principal(req)
    permit(p, "operator", "author")
    j = object_for(p, "jobs", jid)
    if j["status"] in ("accepted", "running"):
        put(p["tenant"], "jobs", {**j, "status": "canceled"}, jid, j["rev"])
    return job(jid, req)


@r.get("/builds/{bid}")
def get_build(bid: str, req: Request):
    p = principal(req)
    b = object_for(p, "builds", bid)
    checked_draft(p, b["model"])
    return b


@r.post("/evaluation-sets")
def case_set(req: Request, b: dict):
    p = principal(req)
    permit(p, "auditor", "reviewer", "author")
    m = checked_draft(p, b["model"])
    if not b["cases"]:
        fail(422, "Provide test cases")
    return put(
        p["tenant"],
        "sets",
        {
            "model": m["id"],
            "project": m["project"],
            "cases": b["cases"],
            "owner": p["actor"],
            "private": b.get("private", False),
        },
    )


@r.post("/evaluations", status_code=202)
def evaluation(req: Request, b: dict):
    p = principal(req)
    permit(p, "auditor", "reviewer", "author", "operator")
    v = object_for(p, "builds", b["build"])
    case = object_for(p, "sets", b["set"])
    if v["model"] != case["model"] or case["private"] and p["actor"] != case["owner"]:
        fail(403, "Evaluation scope mismatch")
    j = enqueue(
        p["tenant"],
        "evaluation",
        {
            "model": v["model"],
            "project": v["project"],
            "cases": case["cases"],
            "digest": v["digest"],
            "set": case["id"],
            "private": case["private"],
        },
        p["actor"],
    )
    return {"id": j["id"], "status": j["status"]}


@r.get("/evaluations/{eid}")
def evaluated(eid: str, req: Request):
    p = principal(req)
    j = object_for(p, "jobs", eid)
    if (
        j["type"] != "evaluation"
        or j["inputs"].get("private")
        and j["actor"] != p["actor"]
    ):
        fail(404, "Resource unavailable")
    checked_draft(p, j["inputs"]["model"])
    return {"status": j["status"], "result": j.get("result")}


def promote(p, b, env, expected):
    b = object_for(p, "builds", b["id"])
    t = p["tenant"]
    if env not in ("development", "staging", "production"):
        fail(422, "Unknown environment")
    if b["status"] != "qualified":
        fail(409, "Passing functional qualification required")
    if env == "production" and not get(t, "production_signoff", b["digest"], True):
        fail(409, "Independent pilot sign-off required")
    if get(t, "revoked", b["digest"], True):
        fail(409, "Withdrawn model digest")
    unpack(readblob(t, b["digest"]))
    alias = b["model"] + ":" + env
    with tx(t):
        old = get(t, "aliases", alias, True)
        generation = old["rev"] if old else 0
        if expected != generation:
            fail(409, "Alias generation changed")
        body = {
            "project": b["project"],
            "model": b["model"],
            "digest": b["digest"],
            "build": b["id"],
            "environment": env,
            "previous": old["build"] if old else None,
            "actor": p["actor"],
        }
        new = put(t, "aliases", body, alias, generation or None)
        put(t, "history", {**body, "alias": alias, "generation": new["rev"]})
        audit(t, p["actor"], "deploy." + env, alias)
        return new


@r.post("/deployments")
def deploy(req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    return promote(
        p,
        object_for(p, "builds", b["build"]),
        b["environment"],
        b["expected_generation"],
    )


@r.post("/deployments/{alias}/rollback")
def rollback(alias: str, req: Request, b: dict):
    p = principal(req)
    permit(p, "operator")
    a = object_for(p, "aliases", alias)
    if not a.get("previous"):
        fail(409, "No previous deployment")
    return promote(
        p,
        object_for(p, "builds", a["previous"]),
        a["environment"],
        b["expected_generation"],
    )


@r.get("/builds/{bid}/export")
def export(bid: str, req: Request):
    p = principal(req)
    permit(p, "author", "reviewer", "operator")
    b = object_for(p, "builds", bid)
    checked_draft(p, b["model"])
    raw = readblob(p["tenant"], b["digest"])
    model, _ = unpack(raw)
    if not all_visible(p, b["model"], model["blocks"]):
        fail(403, "Bundle contains restricted evidence")
    return Response(
        raw,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{b["model"]}.lkm"'
        },
    )


@r.post("/models/{mid}/import")
async def import_bundle(mid: str, req: Request, file: UploadFile = File(...)):
    p = principal(req)
    write(p)
    m = checked_draft(p, mid)
    raw = await file.read(160 * 1024**2 + 1)
    if len(raw) > 160 * 1024**2:
        fail(413, "Bundle too large")
    d, _ = unpack(raw)
    return put(
        p["tenant"],
        "models",
        {**m, "approval": None, "author": p["actor"], "draft": d},
        mid,
        m["rev"],
    )


@r.get("/audit")
def audits(req: Request, offset: int = 0):
    p = principal(req)
    permit(p, "admin")
    return listing(p["tenant"], "audit")[max(0, offset) : max(0, offset) + 100]


@r.post("/keys")
def issue(req: Request, b: dict):
    p = principal(req)
    permit(p, "admin")
    return {"key": token(p["tenant"], b["name"], "developer", b["projects"])}


@r.delete("/keys/{kid}")
def revoke(kid: str, req: Request):
    p = principal(req)
    permit(p, "admin")
    k = get(p["tenant"], "keys", kid)
    put(p["tenant"], "keys", {**k, "active": False}, kid, k["rev"])
    return {"revoked": True}
