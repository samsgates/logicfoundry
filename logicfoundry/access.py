import hashlib, hmac, secrets, os, time
from fastapi import APIRouter, Request, Response
from .storage import *

router = APIRouter()
ROLES = {"admin", "author", "reviewer", "operator", "developer", "auditor"}


def principal(req: Request):
    header = req.headers.get("authorization", "")
    session = req.cookies.get("lf_session")
    if header:
        if not header.startswith("Bearer "):
            fail(401, "Bearer credential required")
        p = auth(header[7:])
        return current_membership(p)
    p = auth(session)
    if req.method not in ("GET", "HEAD", "OPTIONS") and not hmac.compare_digest(
        req.headers.get("x-csrf-token", ""), p.get("csrf", "-")
    ):
        fail(403, "CSRF token required")
    return current_membership(p)


def current_membership(p):
    grant = get(p["tenant"], "grants", p["actor"], True)
    if grant and not grant.get("active", True):
        fail(403, "Membership revoked")
    if grant and p.get("csrf"):
        p["role"] = grant["role"]
    return p


def permit(p, *roles):
    if p["role"] not in roles and p["role"] != "admin":
        fail(403, "Insufficient role")


def scope(p, project):
    grant = get(p["tenant"], "grants", p["actor"], True)
    if grant and not grant.get("active", True):
        fail(403, "Membership revoked")
    for grants in (p.get("projects"), grant.get("projects") if grant else None):
        if grants is not None and project not in grants:
            fail(404, "Resource unavailable")
    return project


def object_for(p, kind, id):
    v = get(p["tenant"], kind, id)
    scope(p, v.get("project") or (v.get("inputs") or {}).get("project") or id)
    return v


def _source_visible(p, mid, s):
    return bool(
        s
        and s["model"] == mid
        and not s.get("retired")
        and (s.get("readers") is None or p["actor"] in s["readers"])
    )


def visible(p, mid, sid):
    return _source_visible(p, mid, get(p["tenant"], "sources", sid, True))


def visible_sources(p, mid, blocks):
    """Visibility per distinct source of ``blocks``: one lookup per source, not per block.

    Source records carry their compiled sections, so re-reading one for every
    block made large (dataset) models cost seconds per request.
    """
    return {
        sid: visible(p, mid, sid)
        for sid in {b.get("source") for b in blocks if b.get("source")}
    }


def all_visible(p, mid, blocks):
    return all(visible_sources(p, mid, blocks).values())


def itemlist(p, k):
    out = []
    for v in listing(p["tenant"], k):
        try:
            scope(
                p, v.get("project") or (v.get("inputs") or {}).get("project") or v["id"]
            )
        except HTTPException:
            continue
        if k == "sources" and not _source_visible(p, v["model"], v):
            continue
        out.append(v)
    return out


def login(t, actor, role, res):
    csrf = secrets.token_urlsafe(24)
    raw = token(t, actor, role)
    p = auth(raw)
    put(
        t,
        "keys",
        {**p, "csrf": csrf, "expires": time.time() + 28800},
        p["id"],
        p["rev"],
    )
    res.set_cookie(
        "lf_session",
        raw,
        httponly=True,
        secure=os.getenv("LF_ENV") == "production",
        samesite="lax",
        max_age=28800,
    )
    return {
        "actor": actor,
        "role": role,
        "tenant": t,
        "csrf": csrf,
        "demo": os.getenv("LF_DEMO") == "1" and os.getenv("LF_ENV") != "production",
    }


@router.post("/auth/demo")
def demo(body: dict, res: Response):
    if os.getenv("LF_DEMO", "0") != "1" or os.getenv("LF_ENV") == "production":
        fail(404, "Demo unavailable")
    role = body.get("role", "author")
    if role not in ROLES:
        fail(400, "Invalid role")
    return login("demo", "demo-" + role, role, res)


@router.get("/auth/me")
def me(req: Request):
    p = principal(req)
    return {
        **{k: p.get(k) for k in ("actor", "role", "tenant", "csrf")},
        "demo": os.getenv("LF_DEMO") == "1" and os.getenv("LF_ENV") != "production",
    }


@router.post("/auth/logout")
def logout(req: Request, res: Response):
    p = principal(req)
    put(p["tenant"], "keys", {**p, "active": False}, p["id"], p["rev"])
    res.delete_cookie("lf_session")
    return {"signed_out": True}


@router.get("/auth/oidc/start")
def oidc_start():
    import httpx, base64
    from urllib.parse import urlencode
    from fastapi.responses import RedirectResponse

    issuer = os.getenv("LF_OIDC_ISSUER", "")
    if not issuer.startswith("https://"):
        fail(503, "Configure an HTTPS OIDC issuer")
    cfg = (
        httpx.get(issuer.rstrip("/") + "/.well-known/openid-configuration", timeout=5)
        .raise_for_status()
        .json()
    )
    state = secrets.token_urlsafe(36)
    verifier = secrets.token_urlsafe(48)
    nonce = secrets.token_urlsafe(30)
    put(
        "_system",
        "oidc",
        {"expires": time.time() + 300, "verifier": verifier, "nonce": nonce},
        sha(state.encode()),
    )
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    params = {
        "client_id": os.environ["LF_OIDC_CLIENT_ID"],
        "redirect_uri": os.environ["LF_OIDC_CALLBACK"],
        "response_type": "code",
        "scope": "openid",
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    resp = RedirectResponse(cfg["authorization_endpoint"] + "?" + urlencode(params))
    resp.set_cookie(
        "lf_oidc", state, httponly=True, secure=True, samesite="lax", max_age=300
    )
    return resp


@router.get("/auth/oidc/callback")
def oidc_callback(req: Request, code: str, state: str):
    import jwt, httpx
    from fastapi.responses import RedirectResponse

    if not hmac.compare_digest(req.cookies.get("lf_oidc", ""), state):
        fail(403, "Invalid login state")
    saved = get("_system", "oidc", sha(state.encode()))
    if saved["expires"] < time.time():
        fail(403, "Expired login")
    put("_system", "oidc", {**saved, "expires": 0}, saved["id"], saved["rev"])
    issuer = os.environ["LF_OIDC_ISSUER"]
    client = os.environ["LF_OIDC_CLIENT_ID"]
    cfg = (
        httpx.get(issuer.rstrip("/") + "/.well-known/openid-configuration", timeout=5)
        .raise_for_status()
        .json()
    )
    tok = (
        httpx.post(
            cfg["token_endpoint"],
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": client,
                "client_secret": os.environ["LF_OIDC_CLIENT_SECRET"],
                "redirect_uri": os.environ["LF_OIDC_CALLBACK"],
                "code_verifier": saved["verifier"],
            },
            timeout=8,
        )
        .raise_for_status()
        .json()["id_token"]
    )
    key = jwt.PyJWKClient(cfg["jwks_uri"]).get_signing_key_from_jwt(tok)
    claims = jwt.decode(
        tok,
        key.key,
        algorithms=["RS256", "ES256"],
        issuer=issuer,
        audience=client,
        options={"require": ["exp", "sub", "iat", "nonce"]},
    )
    if claims["nonce"] != saved["nonce"]:
        fail(403, "Invalid nonce")
    member = get("_system", "members", sha((issuer + "|" + claims["sub"]).encode()))
    if not member.get("active", True):
        fail(403, "Membership revoked")
    resp = RedirectResponse("/")
    login(member["tenant"], member["actor"], member["role"], resp)
    resp.delete_cookie("lf_oidc")
    return resp
