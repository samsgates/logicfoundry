"""Import training datasets from Hugging Face or a direct HTTPS link.

Fetching runs in the background worker (job type ``import``), never on the request
path. The downloaded bytes become an ordinary knowledge source, so the same
profiler, column mapping, deterministic conversion and provenance apply as for an
uploaded file. The source records where it came from (``origin``).

Network safety: only HTTPS, no credentials in URLs, no private, loopback or
link-local destinations (checked again on every redirect), a size ceiling, and an
optional host allow-list (``LF_DATASET_HOSTS``). ``HF_TOKEN`` is sent only to
huggingface.co hosts, for gated or private datasets.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import time
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from .datasets import DATASET_EXTENSIONS, max_upload_bytes
from .engine import Invalid

HF_HUB = "https://huggingface.co"
HF_VIEWER = "https://datasets-server.huggingface.co"
HF_ROWS_PAGE = 100  # the dataset viewer's maximum page size
DEFAULT_MAX_ROWS = 20000
MAX_REDIRECTS = 5
_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}(?:/[A-Za-z0-9][\w.-]{0,95})?$")

# Tests replace this to serve canned responses without network access.
transport: httpx.BaseTransport | None = None


def _client(timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(
        transport=transport,
        timeout=timeout,
        follow_redirects=False,
        headers={"User-Agent": "LogicFoundry-dataset-import/1.0"},
    )


def _hf_headers(url: str) -> dict[str, str]:
    host = (urlsplit(url).hostname or "").lower()
    token = os.getenv("HF_TOKEN", "").strip()
    if token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        return {"Authorization": f"Bearer {token}"}
    return {}


def check_url(url: str) -> str:
    """Reject URLs that could reach internal services or leak credentials."""
    parts = urlsplit(url.strip())
    if parts.scheme != "https":
        raise Invalid("Only https:// links can be imported")
    if parts.username or parts.password:
        raise Invalid("Links must not contain credentials")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise Invalid("Link has no host")
    allowed = [h.strip().lower() for h in os.getenv("LF_DATASET_HOSTS", "").split(",") if h.strip()]
    if allowed and not any(host == h or host.endswith("." + h) for h in allowed):
        raise Invalid(f"Host {host} is not in LF_DATASET_HOSTS")
    if os.getenv("LF_ALLOW_PRIVATE_URLS", "").lower() not in ("1", "true", "yes"):
        try:
            literal = ipaddress.ip_address(host.strip("[]"))
            addrs = [literal]
        except ValueError:
            if host in ("localhost",) or host.endswith((".local", ".internal", ".localhost")):
                raise Invalid("Internal hosts cannot be imported from")
            try:
                infos = socket.getaddrinfo(host, parts.port or 443, proto=socket.IPPROTO_TCP)
                addrs = [ipaddress.ip_address(i[4][0]) for i in infos]
            except (socket.gaierror, UnicodeError):
                # Resolution can fail behind an egress proxy; the proxy then decides.
                addrs = []
        for ip in addrs:
            if not ip.is_global:
                raise Invalid("Links to private or internal addresses are not allowed")
    return url.strip()


def _get(client: httpx.Client, url: str, *, max_bytes: int, stream: bool = True) -> tuple[bytes, httpx.Response]:
    """GET with manual, re-checked redirects and a streaming size ceiling."""
    for _ in range(MAX_REDIRECTS + 1):
        check_url(url)
        with client.stream("GET", url, headers=_hf_headers(url)) as res:
            if res.status_code in (301, 302, 303, 307, 308) and res.headers.get("location"):
                url = str(httpx.URL(url).join(res.headers["location"]))
                continue
            if res.status_code == 401 or res.status_code == 403:
                raise Invalid("The dataset is private or gated. Set HF_TOKEN on the server, or use a public link.")
            if res.status_code == 404:
                raise Invalid("Not found: " + url)
            if res.status_code >= 400:
                raise Invalid(f"Download failed with HTTP {res.status_code}")
            declared = int(res.headers.get("content-length") or 0)
            if declared > max_bytes:
                raise Invalid(f"File is larger than the {max_bytes // 1024**2} MiB limit")
            buf = bytearray()
            for chunk in res.iter_bytes():
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise Invalid(f"File is larger than the {max_bytes // 1024**2} MiB limit")
            return bytes(buf), res
    raise Invalid("Too many redirects")


def _get_json(client: httpx.Client, url: str) -> Any:
    data, _ = _get(client, url, max_bytes=20 * 1024**2)
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        raise Invalid("Unexpected response from " + urlsplit(url).hostname) from e


# ---------------------------------------------------------------------------
# Hugging Face
# ---------------------------------------------------------------------------


def parse_hf_ref(ref: str) -> tuple[str, str | None]:
    """'owner/name' or a huggingface.co/datasets URL -> (repo_id, file path or None)."""
    ref = (ref or "").strip()
    m = re.match(r"^https://huggingface\.co/datasets/([^/?#]+(?:/[^/?#]+)?)(?:/(?:blob|resolve|tree)/[^/]+/(.+))?/?$", ref)
    if m:
        repo, path = m.group(1), m.group(2)
    else:
        repo, path = ref, None
    repo = repo.strip("/")
    if not _REPO_RE.match(repo) or ".." in repo:
        raise Invalid("Enter a Hugging Face dataset id like 'owner/name' or its URL")
    return repo, (path.split("?")[0] if path else None)


def hf_inspect(ref: str) -> dict[str, Any]:
    """List importable files and viewer splits for a Hugging Face dataset."""
    repo, path = parse_hf_ref(ref)
    with _client(30.0) as c:
        info = _get_json(c, f"{HF_HUB}/api/datasets/{repo}")
        files = [
            s["rfilename"]
            for s in info.get("siblings") or []
            if isinstance(s, dict)
            and PurePosixPath(str(s.get("rfilename", ""))).suffix.lower() in DATASET_EXTENSIONS
            and not str(s.get("rfilename", "")).startswith(".")
        ]
        splits: list[dict[str, str]] = []
        viewer_error = None
        try:
            sp = _get_json(c, f"{HF_VIEWER}/splits?dataset={quote(repo, safe='')}")
            splits = [
                {"config": x["config"], "split": x["split"]}
                for x in sp.get("splits") or []
                if isinstance(x, dict) and x.get("config") and x.get("split")
            ]
        except Invalid as e:
            viewer_error = str(e)
    return {
        "dataset": repo,
        "file": path,
        "files": files[:200],
        "splits": splits[:50],
        "gated": bool(info.get("gated")),
        "license": ((info.get("cardData") or {}).get("license")),
        "description": str((info.get("cardData") or {}).get("pretty_name") or info.get("description") or "")[:300],
        "viewer_error": viewer_error,
    }


def hf_fetch(
    ref: str,
    *,
    file: str | None = None,
    config: str | None = None,
    split: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    revision: str = "main",
) -> tuple[str, bytes, dict[str, Any]]:
    """Download one dataset file, or page rows from the dataset viewer into JSONL."""
    repo, path = parse_hf_ref(ref)
    file = file or path
    limit = max_upload_bytes("x.jsonl")
    slug = repo.replace("/", "__")
    origin: dict[str, Any] = {"provider": "huggingface", "dataset": repo, "revision": revision}
    with _client(120.0) as c:
        if file:
            if ".." in file or PurePosixPath(file).suffix.lower() not in DATASET_EXTENSIONS:
                raise Invalid("Choose a .jsonl, .ndjson, .json, .csv or .tsv file from the dataset")
            url = f"{HF_HUB}/datasets/{repo}/resolve/{quote(revision, safe='')}/{quote(file)}"
            data, _ = _get(c, url, max_bytes=limit)
            origin.update(file=file, url=url)
            return f"{slug}__{PurePosixPath(file).name}", data, origin

        if not (config and split):
            sp = _get_json(c, f"{HF_VIEWER}/splits?dataset={quote(repo, safe='')}").get("splits") or []
            if not sp:
                raise Invalid("This dataset has no viewer splits. Pick one of its files instead.")
            pick = next((x for x in sp if x.get("split") == (split or "train")), sp[0])
            config, split = config or pick["config"], split or pick["split"]
        max_rows = max(1, min(int(max_rows or DEFAULT_MAX_ROWS), 200000))
        lines: list[str] = []
        size = 0
        total = None
        offset = 0
        while offset < max_rows:
            n = min(HF_ROWS_PAGE, max_rows - offset)
            url = (
                f"{HF_VIEWER}/rows?dataset={quote(repo, safe='')}&config={quote(config, safe='')}"
                f"&split={quote(split, safe='')}&offset={offset}&length={n}"
            )
            page = _get_json(c, url)
            rows = page.get("rows") or []
            total = page.get("num_rows_total", total)
            for r in rows:
                line = json.dumps(r.get("row", r), ensure_ascii=False)
                size += len(line) + 1
                if size > limit:
                    raise Invalid(f"Rows exceed the {limit // 1024**2} MiB limit; lower the row count")
                lines.append(line)
            offset += len(rows)
            if len(rows) < n or (total is not None and offset >= total):
                break
        if not lines:
            raise Invalid("No rows returned for that config and split")
        origin.update(config=config, split=split, rows=len(lines), rows_total=total)
        return f"{slug}__{config}__{split}.jsonl", ("\n".join(lines) + "\n").encode(), origin


def url_fetch(url: str) -> tuple[str, bytes, dict[str, Any]]:
    """Download a dataset file from a direct HTTPS link (data portals, GitHub raw…)."""
    url = check_url(url)
    path_name = PurePosixPath(urlsplit(url).path).name or "dataset"
    with _client(120.0) as c:
        data, res = _get(c, url, max_bytes=max_upload_bytes("x.jsonl"))
    suffix = PurePosixPath(path_name).suffix.lower()
    if suffix not in DATASET_EXTENSIONS:
        ctype = res.headers.get("content-type", "").split(";")[0].strip().lower()
        guessed = {
            "text/csv": ".csv",
            "text/tab-separated-values": ".tsv",
            "application/json": ".json",
            "application/x-ndjson": ".jsonl",
            "application/jsonl": ".jsonl",
            "application/jsonlines": ".jsonl",
        }.get(ctype)
        if not guessed:
            raise Invalid("The link must point to a .jsonl, .json, .csv or .tsv file")
        path_name = (PurePosixPath(path_name).stem or "dataset") + guessed
    name = re.sub(r"[^\w.-]+", "_", path_name)[:120]
    return name, data, {"provider": "url", "url": url}


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def create_source(t: str, model: dict[str, Any], name: str, data: bytes, actor: str, origin: dict[str, Any] | None = None) -> dict[str, Any]:
    """Store bytes as a new knowledge source version and queue its conversion."""
    from .jobs import enqueue
    from .storage import blob, listing, put, tx

    digest = blob(t, data)
    same_name = [
        s
        for s in listing(t, "sources")
        if s["model"] == model["id"] and s["name"] == name and not s.get("removed")
    ]
    previous = next((s for s in same_name if s["blob"] == digest), None)
    if previous:
        return {"source": previous["id"], "job": previous.get("job"), "duplicate": True}
    with tx(t):
        s = put(
            t,
            "sources",
            {
                "previous_version": same_name[0]["id"] if same_name else None,
                "version": len(same_name) + 1,
                "model": model["id"],
                "project": model["project"],
                "name": name,
                "blob": digest,
                "size": len(data),
                "status": "processing",
                "readers": None,
                **({"origin": {**origin, "fetched_at": time.time()}} if origin else {}),
            },
        )
        j = enqueue(t, "convert", {"source": s["id"], "project": model["project"], "model": model["id"]}, actor)
        put(t, "sources", {**s, "job": j["id"]}, s["id"], s["rev"])
    return {"source": s["id"], "job": j["id"]}


def run_import(t: str, a: dict[str, Any], actor: str) -> dict[str, Any]:
    """Worker entry point for ``import`` jobs."""
    from .storage import get

    model = get(t, "models", a["model"])
    if a["provider"] == "huggingface":
        name, data, origin = hf_fetch(
            a["dataset"],
            file=a.get("file"),
            config=a.get("config"),
            split=a.get("split"),
            max_rows=a.get("max_rows") or DEFAULT_MAX_ROWS,
        )
    elif a["provider"] == "url":
        name, data, origin = url_fetch(a["url"])
    else:
        raise Invalid("Unknown import provider")
    out = create_source(t, model, name, data, actor, origin)
    return {**out, "name": name, "size": len(data), "origin": origin}
