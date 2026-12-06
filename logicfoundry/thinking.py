"""Small Language Model (SLM) Thinking Engine powered by llama.cpp (CPU-optimized).

Combines a fast local SLM (default: Qwen3.5-0.8B via THINKING_MODEL in .env) with
LogicFoundry's deterministic LKM engine:
  SLM (language flexibility, query expansion, fluent synthesis)
+ LKM (100% verified OKF knowledge, typed rule engine, proofs, fidelity guardrails)
= Domain-Specific Super Intelligence on CPU.

Key CPU latency & safety invariants:
1. Persistent warm llama-server daemon (zero per-request model reload).
2. Prompt KV-cache reuse (`cache_prompt: true` + `--cache-reuse 256`).
3. Fast mode disables Qwen3.5 `<think>` token bloat (`enable_thinking: false`);
   Deep Think mode allows a bounded reasoning budget surfaced in the Inspector.
4. Confidence-gated tiering: deterministic CPU NLU/RAG runs first (<5ms); SLM is
   called only when it adds intelligence (ambiguous NLU, borderline RAG, synthesis).
5. Post-generation deterministic Fidelity Gate verifies every number, date, ID, and
   selected decision values against the LKM context.
6. Graceful zero-error fallback to pure deterministic LKM when llama-server is off.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator

import httpx

from .common import BASE, env_or_dotenv as _env_or_dotenv
from .common import normalize_number_text as _normalize_number_text
from .compose import validate_response_schema

DEFAULT_THINKING_MODEL = "Qwen3.5-0.8B"
DEFAULT_THINKING_QUANT = "Q4_K_M"
DEFAULT_THINKING_URL = "http://127.0.0.1:8092"
DEFAULT_THINKING_MODE = "auto"  # auto | fast | deep | off
DEFAULT_LLAMA_RELEASE = "b13024"

# Known friendly model names -> HuggingFace GGUF repo & filename prefix
KNOWN_THINKING_MODELS: dict[str, dict[str, str]] = {
    "qwen3.5-0.8b": {
        "repo": "unsloth/Qwen3.5-0.8B-GGUF",
        "prefix": "Qwen3.5-0.8B",
        "default_quant": "Q4_K_M",
    },
    "qwen3.5-2b": {
        "repo": "unsloth/Qwen3.5-2B-GGUF",
        "prefix": "Qwen3.5-2B",
        "default_quant": "Q4_K_M",
    },
    "qwen3.5-4b": {
        "repo": "unsloth/Qwen3.5-4B-GGUF",
        "prefix": "Qwen3.5-4B",
        "default_quant": "Q4_K_M",
    },
    "qwen3-0.6b": {
        "repo": "unsloth/Qwen3-0.6B-GGUF",
        "prefix": "Qwen3-0.6B",
        "default_quant": "Q4_K_M",
    },
    "qwen3-1.7b": {
        "repo": "unsloth/Qwen3-1.7B-GGUF",
        "prefix": "Qwen3-1.7B",
        "default_quant": "Q4_K_M",
    },
    "qwen3-4b": {
        "repo": "unsloth/Qwen3-4B-GGUF",
        "prefix": "Qwen3-4B",
        "default_quant": "Q4_K_M",
    },
}

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)

# Ultra-compact static system prompts -> minimal CPU prefill + maximal KV-cache reuse!
NLU_SYSTEM_PROMPT = (
    "Domain NLU parser. Output strict JSON matching the schema using ONLY allowed goals and fields."
)

EXPAND_SYSTEM_PROMPT = (
    "Domain search optimizer. Output strict JSON with 3-5 domain keywords and 1 short query."
)

SYNTH_SYSTEM_PROMPT = (
    "Answer the user question concisely using ONLY the verified EVIDENCE and RULE DECISION. "
    "Copy all numbers, dates, and IDs verbatim without changing them. "
    "End with the source ID shown in EVIDENCE (such as [B1]). Never invent facts."
)


def thinking_model_name(override: str | None = None) -> str:
    """Resolve THINKING_MODEL from override -> os.environ -> repo .env -> default."""
    return (override or "").strip() or _env_or_dotenv("THINKING_MODEL") or DEFAULT_THINKING_MODEL


def thinking_quant(override: str | None = None) -> str:
    return (override or "").strip() or _env_or_dotenv("THINKING_QUANT") or DEFAULT_THINKING_QUANT


def thinking_url(override: str | None = None) -> str:
    return (
        (override or "").strip() or _env_or_dotenv("THINKING_URL") or DEFAULT_THINKING_URL
    ).rstrip("/")


def thinking_mode(override: str | None = None) -> str:
    val = ((override or "").strip() or _env_or_dotenv("THINKING_MODE") or DEFAULT_THINKING_MODE).lower()
    return val if val in ("auto", "fast", "deep", "off") else DEFAULT_THINKING_MODE


def thinking_threads() -> int:
    raw = _env_or_dotenv("THINKING_THREADS")
    if raw and raw.isdigit() and int(raw) > 0:
        return int(raw)
    # Leave 1 core free on >=4-core hosts to prevent ggml barrier preemption stalls under OS/app load
    cores = os.cpu_count() or 4
    try:
        if platform.system() == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=2
            ).strip()
            if out.isdigit() and int(out) > 0:
                cores = int(out)
    except Exception:
        pass
    if cores >= 4:
        return min(8, cores - 1)
    return max(1, cores)


def resolve_thinking_model(
    spec: str | None = None,
    quant: str | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve THINKING_MODEL string into local GGUF path + HuggingFace download metadata."""
    raw = thinking_model_name(spec)
    q = thinking_quant(quant)
    mdir = models_dir or (BASE / "models")

    # 1. Explicit local GGUF file path
    p = Path(raw).expanduser()
    if p.suffix.lower() == ".gguf":
        return {
            "name": raw,
            "alias": p.stem,
            "local_path": p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve(),
            "repo": None,
            "filename": p.name,
            "quant": q,
            "download_url": None,
        }

    # 2. Friendly name lookup (e.g. "Qwen3.5-0.8B" or "Qwen3.5-0.8B:Q4_0")
    base_name = raw
    if ":" in raw and "/" not in raw:
        base_name, q = raw.split(":", 1)
    key = base_name.strip().lower()
    if key in KNOWN_THINKING_MODELS:
        info = KNOWN_THINKING_MODELS[key]
        eff_q = q or info["default_quant"]
        fname = f"{info['prefix']}-{eff_q}.gguf"
        repo = info["repo"]
        return {
            "name": raw,
            "alias": base_name.strip(),
            "local_path": mdir / fname,
            "repo": repo,
            "filename": fname,
            "quant": eff_q,
            "download_url": f"https://huggingface.co/{repo}/resolve/main/{fname}",
        }

    # 3. Direct HuggingFace repo spec: "org/repo:QUANT" or "org/repo/file.gguf"
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) >= 3 and parts[-1].endswith(".gguf"):
            repo = "/".join(parts[:2])
            fname = parts[-1]
        else:
            repo_part = raw
            if ":" in raw:
                repo_part, q = raw.split(":", 1)
            repo = repo_part
            stem = repo.split("/")[-1].removesuffix("-GGUF").removesuffix("-gguf")
            fname = f"{stem}-{q}.gguf"
        return {
            "name": raw,
            "alias": repo.split("/")[-1],
            "local_path": mdir / fname,
            "repo": repo,
            "filename": fname,
            "quant": q,
            "download_url": f"https://huggingface.co/{repo}/resolve/main/{fname}",
        }

    # 4. Fallback: search models_dir for matching .gguf
    fname = f"{raw}-{q}.gguf"
    return {
        "name": raw,
        "alias": raw,
        "local_path": mdir / fname,
        "repo": f"unsloth/{raw}-GGUF",
        "filename": fname,
        "quant": q,
        "download_url": f"https://huggingface.co/unsloth/{raw}-GGUF/resolve/main/{fname}",
    }


def find_llama_server(home: Path | None = None) -> Path | None:
    """Locate llama-server binary in PATH, LF_LLAMA_SERVER, or <home>/bin/ (default .logicfoundry)."""
    explicit = _env_or_dotenv("LF_LLAMA_SERVER")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    bin_root = (home or BASE) / "bin" / "llama.cpp"
    if bin_root.exists():
        for cand in [
            bin_root / "llama-server",
            *bin_root.glob("**/llama-server"),
        ]:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def _llama_release_asset_name(tag: str) -> str:
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name == "darwin":
        arch = "arm64" if mach in ("arm64", "aarch64") else "x64"
        return f"llama-{tag}-bin-macos-{arch}.tar.gz"
    if sys_name == "linux":
        arch = "arm64" if mach in ("arm64", "aarch64") else "x64"
        return f"llama-{tag}-bin-ubuntu-{arch}.tar.gz"
    raise RuntimeError(f"Unsupported OS for automatic llama.cpp binary download: {sys_name}/{mach}")


def ensure_llama_server_binary(
    *, tag: str | None = None, progress_cb=None, home: Path | None = None
) -> Path:
    """Ensure llama-server binary is available, downloading official prebuilt release if missing."""
    existing = find_llama_server(home)
    if existing:
        return existing

    release_tag = tag or _env_or_dotenv("LF_LLAMA_CPP_TAG") or DEFAULT_LLAMA_RELEASE
    asset = _llama_release_asset_name(release_tag)
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}/{asset}"
    dest_dir = (home or BASE) / "bin" / "llama.cpp"
    dest_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(f"Downloading llama.cpp ({release_tag}: {asset})...")
    with tempfile.NamedTemporaryFile(dir=dest_dir, suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with httpx.Client(follow_redirects=True, timeout=300.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as out_f:
                    for chunk in resp.iter_bytes(1024 * 256):
                        out_f.write(chunk)
        if asset.endswith(".tar.gz"):
            with tarfile.open(tmp_path, "r:gz") as tf:
                tf.extractall(dest_dir)
        elif asset.endswith(".zip"):
            with zipfile.ZipFile(tmp_path, "r") as zf:
                zf.extractall(dest_dir)
    finally:
        tmp_path.unlink(missing_ok=True)

    binary = find_llama_server(home)
    if not binary:
        raise RuntimeError(f"Downloaded {asset} but could not find llama-server executable")
    binary.chmod(binary.stat().st_mode | 0o111)
    return binary


def ensure_gguf_model(
    spec: str | None = None,
    quant: str | None = None,
    *,
    progress_cb=None,
    models_dir: Path | None = None,
) -> Path:
    """Ensure the GGUF file for THINKING_MODEL exists locally, downloading with resume support."""
    info = resolve_thinking_model(spec, quant, models_dir)
    local_path: Path = info["local_path"]
    if local_path.exists() and local_path.stat().st_size > 10_000_000:
        return local_path
    url = info.get("download_url")
    if not url:
        raise FileNotFoundError(f"GGUF file not found: {local_path}")

    local_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = local_path.with_suffix(".gguf.part")
    resume_pos = part_path.stat().st_size if part_path.exists() else 0
    headers: dict[str, str] = {}
    hf_token = _env_or_dotenv("HF_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    if progress_cb:
        progress_cb(f"Downloading {info['filename']} from {info['repo']}...")

    with httpx.Client(follow_redirects=True, timeout=600.0) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416:
                # Already complete in .part
                pass
            else:
                resp.raise_for_status()
                mode = "ab" if resp.status_code == 206 and resume_pos > 0 else "wb"
                total = int(resp.headers.get("content-length", "0")) + (
                    resume_pos if mode == "ab" else 0
                )
                done = resume_pos if mode == "ab" else 0
                last_pct = -1
                with open(part_path, mode) as out_f:
                    for chunk in resp.iter_bytes(1024 * 512):
                        out_f.write(chunk)
                        done += len(chunk)
                        if progress_cb and total > 0:
                            pct = int(done * 100 / total)
                            if pct >= last_pct + 10:
                                last_pct = pct
                                progress_cb(
                                    f"  {info['filename']}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)"
                                )

    if part_path.exists() and part_path.stat().st_size > 10_000_000:
        part_path.replace(local_path)
    if not local_path.exists():
        raise RuntimeError(f"Failed to download GGUF model to {local_path}")
    return local_path


def build_server_command(
    binary: Path,
    gguf_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8092,
    alias: str | None = None,
    ctx_size: int | None = None,
    threads: int | None = None,
) -> list[str]:
    """Build CPU-tuned llama-server command line for minimal latency & zero barrier stalls."""
    threads = str(threads or thinking_threads())
    ctx = str(ctx_size or "") or _env_or_dotenv("THINKING_CTX") or "2048"
    parallel = _env_or_dotenv("THINKING_PARALLEL") or "1"
    model_alias = alias or thinking_model_name()
    return [
        str(binary),
        "-m",
        str(gguf_path),
        "--alias",
        model_alias,
        "--host",
        host,
        "--port",
        str(port),
        "-t",
        threads,
        "-tb",
        threads,
        "--poll",
        "0",
        "-c",
        ctx,
        "--parallel",
        parallel,
        "-b",
        "512",
        "-ub",
        "256",
        "--cache-reuse",
        "256",
        "--jinja",
        "--reasoning-budget",
        "0",
        "--no-webui",
    ]


def _parse_url_host_port(url: str) -> tuple[str, int]:
    from urllib.parse import urlparse

    u = urlparse(url)
    return (u.hostname or "127.0.0.1"), (u.port or 8092)


def strip_thinking_tags(text: str) -> tuple[str, str]:
    """Separate optional `<think>...</think>` reasoning trace from the clean final answer."""
    if not text:
        return "", ""
    traces = [m.strip() for m in _THINK_TAG_RE.findall(text) if m.strip()]
    clean = _THINK_TAG_RE.sub("", text).strip()
    # Handle truncated unclosed <think> tag if budget hit mid-thought
    if "<think>" in clean.lower():
        idx = clean.lower().find("<think>")
        traces.append(clean[idx + 7 :].strip())
        clean = clean[:idx].strip()
    return clean, "\n".join(traces)


_VALUE = re.compile(
    r"(?<![\w.])(?:[a-z]+-\d+|\d{4}-\d{2}-\d{2}|[$€£₹]?-?\d+(?:[.,]\d+)*(?:\s?%)?)(?!\w)"
)


def _material_values(text: str) -> set[str]:
    return {
        token.replace(" ", "") for token in _VALUE.findall(_normalize_number_text(text))
    }


def _check_quantitative_sentences(text: str, passages: list[dict[str, Any]]) -> bool:
    # When the prompt offers competing quantitative clauses, preserve whole
    # sentences and their conditions. Fall back on uncertain paraphrases.
    source_sentences = set()
    for passage in passages[:3]:
        body = str(passage.get("text") or passage.get("summary") or "")[:360]
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
            source_sentences.add(sentence.strip().casefold().rstrip(".!?"))
    if len(_material_values(" ".join(source_sentences))) <= 1:
        return True
    prose = re.sub(r"\[[^\]\n]+\]", "", text)
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", prose):
        claim = sentence.strip().casefold().rstrip(".!?").strip()
        if _material_values(claim) and claim not in source_sentences:
            return False
    return True


def verify_slm_output(
    slm_text: str,
    context_text: str,
    *,
    user_query: str = "",
    expected_output: dict[str, Any] | None = None,
    required_citations: list[str] | None = None,
) -> tuple[bool, str, list[str]]:
    """Check material tokens and citation IDs against the supplied evidence."""
    clean = (slm_text or "").strip()
    if not clean:
        return False, "", ["Empty SLM output"]

    violations: list[str] = []

    # User questions can contain guesses. Only the supplied evidence and evaluated
    # facts can support a generated value. Match complete tokens, including units.
    allowed_ids = set(required_citations or [])
    cited_ids: set[str] = set()

    def strip_marker(match: re.Match[str]) -> str:
        tokens = {part.strip() for part in match[1].split(",")}
        if tokens <= allowed_ids:
            cited_ids.update(tokens)
            return " "
        if any(re.fullmatch(r"[\w.-]*[A-Za-z][\w.-]*", token) for token in tokens):
            violations.append("Unknown source citation " + match[0])
        return match[0]

    without_cites = re.sub(r"\[([^\[\]\n]{1,180})\]", strip_marker, clean)
    corpus = re.sub(r"(?m)^\[[^\]\n]+\]", "", context_text)
    for tok in sorted(_material_values(without_cites) - _material_values(corpus)):
        violations.append(f"Ungrounded value '{tok}'")

    if isinstance(expected_output, dict):
        low_clean = clean.casefold()
        for k, value in expected_output.items():
            if k not in ("passages", "answer") and isinstance(
                value, (str, bool, int, float)
            ):
                if str(value).casefold() not in low_clean:
                    violations.append(
                        f"Missing authoritative decision value '{value}' for '{k}'"
                    )

    if violations:
        return False, clean, violations

    # 3. Guarantee authoritative citation markers appear on the grounded answer
    cites = [c for c in dict.fromkeys(required_citations or []) if c]
    if cites and not cited_ids:
        clean = clean.rstrip() + "  [" + ", ".join(cites) + "]"

    return True, clean, []


class ThinkingEngine:
    """Thread-safe persistent HTTP client for an SLM server with health caching & LRU cache.

    With no arguments it follows the platform settings (THINKING_URL, THINKING_MODEL,
    THINKING_MODE) and speaks to a local llama.cpp ``llama-server``. The standalone
    ``lkm`` library passes explicit settings instead, so one process can pair an LKM
    with any OpenAI-compatible server (llama.cpp, Ollama, vLLM, LM Studio, a hosted
    API) without touching environment variables.

    ``flavor`` is ``"llamacpp"`` (sends llama.cpp tuning fields such as
    ``cache_prompt`` and checks ``/health``) or ``"openai"`` (sends only standard
    Chat Completions fields and checks ``/v1/models``).
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        model: str | None = None,
        api_key: str | None = None,
        mode: str | None = None,
        flavor: str = "llamacpp",
        timeout_scale: float = 1.0,
        headers: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if flavor not in ("llamacpp", "openai"):
            raise ValueError("flavor must be 'llamacpp' or 'openai'")
        self._explicit_url = url
        self._explicit_model = (model or "").strip() or None
        self._api_key = api_key or None
        self._explicit_mode = mode
        self.flavor = flavor
        self._timeout_scale = max(0.1, float(timeout_scale or 1.0))
        self._headers = dict(headers or {})
        self._transport = transport
        self._lock = threading.Lock()
        self._client: httpx.Client | None = None
        self._client_url: str = ""
        self._health_checked_at: float = 0.0
        self._healthy: bool = False
        self._server_model: str = ""
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cache_max = 128

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
            self._healthy = False
            self._health_checked_at = 0.0

    @property
    def url(self) -> str:
        u = thinking_url(self._explicit_url)
        # Accept both "http://host:8080" and OpenAI-style "http://host:8080/v1".
        return u[:-3] if u.endswith("/v1") else u

    @property
    def mode(self) -> str:
        return thinking_mode(self._explicit_mode)

    @property
    def model_name(self) -> str:
        return self._explicit_model or self._server_model or thinking_model_name()

    def _get_client(self) -> httpx.Client:
        u = self.url
        with self._lock:
            if self._client is None or self._client_url != u:
                if self._client is not None:
                    try:
                        self._client.close()
                    except Exception:
                        pass
                headers = dict(self._headers)
                if self._api_key:
                    headers["Authorization"] = f"Bearer {self._api_key}"
                self._client = httpx.Client(
                    base_url=u,
                    # Local llama-server must bypass proxies; remote OpenAI-compatible
                    # hosts follow the usual HTTPS_PROXY / CA settings.
                    trust_env=self.flavor == "openai",
                    headers=headers,
                    transport=self._transport,
                    limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
                )
                self._client_url = u
            return self._client

    def invalidate_health(self) -> None:
        with self._lock:
            self._health_checked_at = 0.0

    def is_available(self, *, force: bool = False) -> bool:
        """Fast cached health check (<=250ms on miss, <0.01ms on cached hit)."""
        if self.mode == "off":
            return False
        now = time.monotonic()
        with self._lock:
            ttl = 10.0 if self._healthy else 4.0
            if not force and (now - self._health_checked_at) < ttl:
                return self._healthy
        ok = False
        srv_model = ""
        try:
            c = self._get_client()
            if self.flavor == "llamacpp":
                r = c.get("/health", timeout=0.35)
                if r.status_code == 200:
                    body = r.json() if r.content else {}
                    ok = body.get("status", "ok") == "ok"
            else:
                ok = True
            if ok:
                mr = c.get("/v1/models", timeout=0.5 if self.flavor == "llamacpp" else 3.0)
                if self.flavor == "openai":
                    ok = mr.status_code == 200
                if mr.status_code == 200:
                    data = (mr.json() or {}).get("data") or []
                    if data:
                        srv_model = str(data[0].get("id") or "")
        except Exception:
            ok = False
        with self._lock:
            self._healthy = ok
            self._health_checked_at = time.monotonic()
            if srv_model:
                self._server_model = srv_model
        return ok

    def status(self) -> dict[str, Any]:
        info = resolve_thinking_model(self._explicit_model)
        binary = find_llama_server()
        gguf: Path = info["local_path"]
        live = self.is_available(force=True)
        return {
            "configured_model": self._explicit_model or thinking_model_name(),
            "flavor": self.flavor,
            "mode": self.mode,
            "url": self.url,
            "quant": info["quant"],
            "threads": thinking_threads(),
            "binary_installed": binary is not None,
            "binary_path": str(binary) if binary else None,
            "gguf_installed": gguf.exists() and gguf.stat().st_size > 10_000_000,
            "gguf_path": str(gguf),
            "gguf_size_mb": round(gguf.stat().st_size / 1e6, 1) if gguf.exists() else 0.0,
            "repo": info.get("repo"),
            "live": live,
            "server_model": self._server_model or info["alias"],
        }

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.12,
        enable_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
        timeout: float = 12.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
        }
        if self.flavor == "llamacpp":
            payload.update(
                {
                    "repeat_penalty": 1.08,
                    "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
                }
            )
        else:
            if enable_thinking:
                # Reasoning traces need room before the final answer.
                payload["max_tokens"] = max_tokens + 384
            elif re.search(r"qwen3(?![.\d])", self.model_name.lower()) and messages:
                # Qwen3 soft switch: works on any server, unlike chat_template_kwargs.
                last = dict(messages[-1])
                last["content"] = str(last.get("content", "")) + " /no_think"
                payload["messages"] = [*messages[:-1], last]
        if response_format is not None:
            payload["response_format"] = response_format

        t0 = time.monotonic()
        r = self._get_client().post(
            "/v1/chat/completions", json=payload, timeout=timeout * self._timeout_scale
        )
        r.raise_for_status()
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        data = r.json()
        raw_content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        reasoning_field = (data.get("choices") or [{}])[0].get("message", {}).get("reasoning_content") or ""
        clean, tag_trace = strip_thinking_tags(raw_content)
        trace = "\n".join(x for x in (reasoning_field.strip(), tag_trace) if x)
        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        tok_s = round(float(timings.get("predicted_per_second") or 0.0), 1)
        return {
            "text": clean,
            "thinking_trace": trace,
            "elapsed_ms": elapsed_ms,
            "tokens_per_sec": tok_s,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }

    def slm_understand(
        self,
        query: str,
        *,
        goals: dict[str, Any],
        fields: dict[str, Any],
        aliases: dict[str, str] | None = None,
        prior_goal: str | None = None,
    ) -> dict[str, Any] | None:
        """Escalated NLU pass (strict JSON grammar): resolves ambiguous intent & extracts natural slots."""
        if not self.is_available():
            return None
        primary_goals = {
            gid: (g.get("utterances") or [gid.replace("_", " ")])[:3]
            for gid, g in goals.items()
            if not g.get("auto_okf")
        }
        if not primary_goals:
            return None
        field_desc = {
            k: {
                "type": v.get("type"),
                **({"values": v["values"]} if v.get("values") else {}),
            }
            for k, v in fields.items()
            if v.get("authority") != "connector"
        }
        user_msg = (
            f"Allowed goals: {json.dumps(primary_goals, ensure_ascii=False)}\n"
            f"Allowed fields: {json.dumps(field_desc, ensure_ascii=False)}\n"
            + (f"Previous goal: {prior_goal}\n" if prior_goal else "")
            + f"User query: {query}\n"
            "Return JSON: {\"goal\": string or null, \"dialogue_act\": \"decision|lookup|definition|procedure|list|compare|yes_no|why|what_if|out_of_scope\", \"slots\": {}, \"search_query\": string}."
        )
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "nlu_parse",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "goal": {"type": ["string", "null"]},
                        "dialogue_act": {"type": "string"},
                        "slots": {"type": "object"},
                        "search_query": {"type": "string"},
                    },
                    "required": ["goal", "dialogue_act", "slots", "search_query"],
                },
            },
        }
        try:
            res = self._chat(
                [
                    {"role": "system", "content": NLU_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=96,
                temperature=0.05,
                enable_thinking=False,
                response_format=schema,
                timeout=8.0,
            )
            parsed = json.loads(res["text"])
            if not isinstance(parsed, dict):
                return None
            # Strict validation: only allow real goals and real non-connector fields
            if parsed.get("goal") not in primary_goals:
                parsed["goal"] = None
            clean_slots = {}
            for k, v in (parsed.get("slots") or {}).items():
                if k in field_desc and v is not None:
                    clean_slots[k] = v
            parsed["slots"] = clean_slots
            parsed["elapsed_ms"] = res["elapsed_ms"]
            parsed["tokens_per_sec"] = res["tokens_per_sec"]
            return parsed
        except Exception:
            return None

    def slm_expand_query(
        self,
        query: str,
        *,
        domain_tags: list[str] | None = None,
        aliases: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Fast query rewrite/expansion when CPU Hybrid RAG score is borderline."""
        if not self.is_available():
            return None
        tags_str = ", ".join((domain_tags or [])[:25])
        user_msg = (
            (f"Domain topics: {tags_str}\n" if tags_str else "")
            + f"User query: {query}\n"
            "Output compact JSON with 3-6 domain search keywords and 1 concise search query."
        )
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "query_expand",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "keywords": {"type": "array", "items": {"type": "string"}},
                        "rewritten_query": {"type": "string"},
                    },
                    "required": ["keywords", "rewritten_query"],
                },
            },
        }
        try:
            res = self._chat(
                [
                    {"role": "system", "content": EXPAND_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=64,
                temperature=0.1,
                enable_thinking=False,
                response_format=schema,
                timeout=7.0,
            )
            parsed = json.loads(res["text"])
            if not isinstance(parsed, dict):
                return None
            return {
                "keywords": [str(x) for x in (parsed.get("keywords") or [])[:6]],
                "rewritten_query": str(parsed.get("rewritten_query") or "").strip(),
                "elapsed_ms": res["elapsed_ms"],
                "tokens_per_sec": res["tokens_per_sec"],
            }
        except Exception:
            return None

    def _build_synthesis_messages(
        self,
        query: str,
        *,
        passages: list[dict[str, Any]] | None = None,
        decision: dict[str, Any] | None = None,
        facts: dict[str, Any] | None = None,
        reasons: list[str] | None = None,
        dialogue_act: str = "lookup",
        style: str = "normal",
    ) -> tuple[list[dict[str, str]], str]:
        """Build ultra-compact grounded prompt (minimizes CPU prefill tokens!)."""
        ctx_lines: list[str] = []
        if decision:
            ctx_lines.append("RULE DECISION: " + json.dumps(decision, ensure_ascii=False))
        if facts:
            clean_facts = {k: v for k, v in facts.items() if not str(k).startswith("__")}
            if clean_facts:
                ctx_lines.append("FACTS: " + json.dumps(clean_facts, ensure_ascii=False))
        if reasons:
            ctx_lines.append("REASONS: " + " ".join(reasons[:2]))
        if passages:
            ctx_lines.append("EVIDENCE:")
            for p in passages[:3]:
                title = (p.get("title") or p["id"]).strip()
                body = (p.get("text") or p.get("summary") or "").strip()[:360]
                ctx_lines.append(f"[{p['id']}] {title}: {body}")

        context_text = "\n".join(ctx_lines)
        style_hint = {
            "concise": "Reply in 1-2 short sentences.",
            "detailed": "Give a clear, thorough answer covering conditions and exceptions.",
            "bullets": "Format the answer as concise bullet points.",
        }.get(style, "Reply clearly and naturally in 2-4 sentences.")
        act_hint = {
            "compare": "Use a short Markdown comparison table.",
            "procedure": "Use numbered steps.",
            "list": "Use a bullet list.",
            "yes_no": "Start with Yes, No, or It depends, then explain briefly.",
        }.get(dialogue_act, "")

        user_msg = (
            f"{context_text}\n\n"
            f"Question: {query}\n"
            f"Instructions: {style_hint} {act_hint}".strip()
        )
        return (
            [
                {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            context_text,
        )

    def slm_synthesize(
        self,
        query: str,
        *,
        passages: list[dict[str, Any]] | None = None,
        decision: dict[str, Any] | None = None,
        facts: dict[str, Any] | None = None,
        reasons: list[str] | None = None,
        citations: list[str] | None = None,
        dialogue_act: str = "lookup",
        style: str = "normal",
        effort: str = "fast",
        response_format: dict[str, Any] | None = None,
        cache_key_prefix: str = "",
    ) -> dict[str, Any] | None:
        """Synthesize a fluent grounded response from LKM evidence + run deterministic Fidelity Gate."""
        if not self.is_available():
            return None

        messages, context_text = self._build_synthesis_messages(
            query,
            passages=passages,
            decision=decision,
            facts=facts,
            reasons=reasons,
            dialogue_act=dialogue_act,
            style=style,
        )

        shown_ids = [p["id"] for p in (passages or [])[:3]]
        grounded_citations = [c for c in citations or [] if c in shown_ids] or shown_ids
        # Check LRU response cache (instant <1ms repeat answers!)
        rf_sig = json.dumps(response_format, sort_keys=True) if response_format else ""
        ckey = hashlib.sha256(
            f"{cache_key_prefix}|{query.strip().lower()}|{context_text}|{grounded_citations}|{dialogue_act}|{style}|{effort}|{rf_sig}".encode()
        ).hexdigest()
        with self._lock:
            cached = self._cache.get(ckey)
            if cached is not None:
                self._cache.move_to_end(ckey)
                return {**cached, "cached": True, "elapsed_ms": 0.1}

        is_deep = effort == "deep"
        max_tok = 220 if style == "detailed" or is_deep else (80 if style == "concise" else 140)
        if is_deep:
            max_tok += 96

        try:
            res = self._chat(
                messages,
                max_tokens=max_tok,
                temperature=0.15 if not response_format else 0.05,
                enable_thinking=is_deep,
                response_format=response_format,
                timeout=25.0 if is_deep else 14.0,
            )
        except Exception:
            return None

        # JSON output validation vs natural text fidelity verification
        if response_format and response_format.get("type") in ("json_object", "json_schema"):
            try:
                parsed = json.loads(res["text"])
                if response_format.get("type") == "json_schema":
                    validate_response_schema(parsed, response_format)
                verified, _, violations = verify_slm_output(
                    json.dumps(parsed, ensure_ascii=False),
                    context_text,
                    user_query=query,
                    expected_output=decision,
                    required_citations=grounded_citations,
                )
                out = {
                    "text": json.dumps(parsed, ensure_ascii=False, sort_keys=True),
                    "verified": verified,
                    "violations": violations,
                    "thinking_trace": res["thinking_trace"],
                    "elapsed_ms": res["elapsed_ms"],
                    "tokens_per_sec": res["tokens_per_sec"],
                    "cached": False,
                }
            except Exception as e:
                return {
                    "text": "",
                    "verified": False,
                    "violations": [f"Invalid JSON from SLM: {e}"],
                    "thinking_trace": res["thinking_trace"],
                    "elapsed_ms": res["elapsed_ms"],
                    "tokens_per_sec": res["tokens_per_sec"],
                    "cached": False,
                }
        else:
            verified, cleaned, violations = verify_slm_output(
                res["text"],
                context_text,
                user_query=query,
                expected_output=decision,
                required_citations=grounded_citations,
            )
            if (
                verified
                and passages
                and not _check_quantitative_sentences(cleaned, passages)
            ):
                verified = False
                violations.append(
                    "Quantitative claim does not preserve a complete source sentence"
                )
            out = {
                "text": cleaned,
                "verified": verified,
                "violations": violations,
                "thinking_trace": res["thinking_trace"],
                "elapsed_ms": res["elapsed_ms"],
                "tokens_per_sec": res["tokens_per_sec"],
                "cached": False,
            }

        if out["verified"]:
            with self._lock:
                self._cache[ckey] = out
                self._cache.move_to_end(ckey)
                while len(self._cache) > self._cache_max:
                    self._cache.popitem(last=False)
        return out

    def benchmark(self) -> dict[str, Any]:
        """Run a quick CPU speed benchmark against the live llama-server."""
        if not self.is_available(force=True):
            return {"ok": False, "error": f"llama-server not reachable at {self.url}"}
        res = self._chat(
            [
                {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "EVIDENCE:\n[B1] Standard notice window: Use standard intake within 30 calendar days.\n\n"
                        "Question: What is the standard notice window?\n"
                        "Instructions: Reply in 1 short sentence."
                    ),
                },
            ],
            max_tokens=48,
            temperature=0.1,
            enable_thinking=False,
            timeout=15.0,
        )
        return {
            "ok": True,
            "model": self.model_name,
            "url": self.url,
            "reply": res["text"],
            "elapsed_ms": res["elapsed_ms"],
            "tokens_per_sec": res["tokens_per_sec"],
            "completion_tokens": res["completion_tokens"],
        }


# Singleton engine instance shared across runtime requests
ENGINE = ThinkingEngine()
atexit.register(ENGINE.close)


def hybrid_nlu_assist(
    model: dict[str, Any],
    query: str,
    nlu_info: dict[str, Any],
    *,
    state: dict[str, Any] | None = None,
    effort: str = "auto",
    engine: ThinkingEngine = ENGINE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 1: Confidence-gated SLM escalation when CPU NLU is ambiguous or uncertain."""
    meta: dict[str, Any] = {"used": False}
    if effort == "off" or not engine.is_available():
        return nlu_info, meta

    primary_decision_goals = [
        gid
        for gid, g in (model.get("goals") or {}).items()
        if not g.get("auto_okf") and g.get("kind", "decision") == "decision"
    ]
    if nlu_info.get("policy_lookup"):
        return nlu_info, meta
    needs_assist = nlu_info.get("route") == "clarify_goal" or (
        nlu_info.get("route") == "retrieval"
        and bool(primary_decision_goals)
        and nlu_info.get("dialogue_act") not in ("greeting", "out_of_scope")
        and effort in ("auto", "deep")
        and len(query.split()) >= 4
    )
    if not needs_assist:
        return nlu_info, meta

    parsed = engine.slm_understand(
        query,
        goals=model.get("goals") or {},
        fields=model.get("fields") or {},
        aliases=model.get("aliases"),
        prior_goal=(state or {}).get("goal"),
    )
    if not parsed:
        return nlu_info, meta

    updated = dict(nlu_info)
    # Validate any SLM-extracted slots strictly against engine.normalize
    from .engine import normalize
    from .nlu import extract_slots

    grounded_slots = extract_slots(model, query)
    valid_new_slots: dict[str, Any] = {}
    for k, v in (parsed.get("slots") or {}).items():
        spec = (model.get("fields") or {}).get(k)
        if (
            not spec
            or spec.get("authority") == "connector"
            or "derive" in spec
            or k in updated.get("facts", {})
            or k not in grounded_slots
            or grounded_slots[k] != v
        ):
            continue
        try:
            normalize(v, spec)
            valid_new_slots[k] = v
        except Exception:
            continue
    if valid_new_slots:
        updated["facts"] = {**updated.get("facts", {}), **valid_new_slots}
        updated["new_slots"] = {**updated.get("new_slots", {}), **valid_new_slots}

    if parsed.get("goal") and updated.get("route") in ("clarify_goal", "retrieval"):
        # Only adopt SLM goal if it's a valid primary goal and not contradicted by out_of_scope
        if parsed.get("dialogue_act") != "out_of_scope":
            updated["goal"] = parsed["goal"]
            updated["route"] = "goal"
            updated["alternatives"] = []
            updated["intent_confidence"] = max(updated.get("intent_confidence", 0.0), 0.76)

    if parsed.get("search_query"):
        updated["slm_search_query"] = parsed["search_query"]

    meta = {
        "used": True,
        "elapsed_ms": parsed.get("elapsed_ms", 0.0),
        "tokens_per_sec": parsed.get("tokens_per_sec", 0.0),
        "resolved_goal": parsed.get("goal"),
        "extracted_slots": valid_new_slots,
    }
    return updated, meta


def hybrid_retrieve_with_expansion(
    model: dict[str, Any],
    db: bytes,
    query: str,
    valid_allowed: set[str],
    extras: dict[str, Any],
    *,
    dialogue_act: str = "lookup",
    k: int = 5,
    effort: str = "auto",
    slm_hint_query: str | None = None,
    engine: ThinkingEngine = ENGINE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 2: Fast CPU Hybrid RAG first (<5ms); SLM expands query only when score is borderline."""
    from .artifact import retrieve
    from .rank import mmr_select

    reranker = extras.get("reranker") or {}
    passages = retrieve(
        model,
        db,
        query,
        valid_allowed,
        k=k,
        tfidf_index=extras.get("tfidf"),
        reranker=reranker,
        graph=extras.get("graph"),
        dialogue_act=dialogue_act,
        questions_by_block=extras.get("questions_by_block"),
        use_mmr=True,
    )
    top_score = passages[0]["score"] if passages else 0.0
    meta: dict[str, Any] = {"used": False}

    if (
        effort == "off"
        or dialogue_act == "out_of_scope"
        or (passages and top_score >= 0.42)
        or not engine.is_available()
    ):
        return passages, meta

    domain_tags = sorted(
        {
            str(t).strip()
            for b in model.get("blocks") or []
            for t in (b.get("tags") or [])
            if str(t).strip()
        }
    )
    expanded = (
        {"rewritten_query": slm_hint_query, "keywords": [], "elapsed_ms": 0.0, "tokens_per_sec": 0.0}
        if slm_hint_query and slm_hint_query.lower() != query.lower()
        else engine.slm_expand_query(
            query, domain_tags=domain_tags, aliases=model.get("aliases")
        )
    )
    if not expanded:
        return passages, meta

    exp_q = " ".join(
        [expanded.get("rewritten_query", ""), *(expanded.get("keywords") or [])]
    ).strip()
    if not exp_q:
        return passages, meta

    passages2 = retrieve(
        model,
        db,
        exp_q,
        valid_allowed,
        k=k,
        tfidf_index=extras.get("tfidf"),
        reranker=reranker,
        graph=extras.get("graph"),
        dialogue_act=dialogue_act,
        questions_by_block=extras.get("questions_by_block"),
        use_mmr=True,
    )
    # Fuse original + expanded passages, keeping highest score per block ID
    merged_map: dict[str, dict[str, Any]] = {}
    for p in passages + passages2:
        pid = p["id"]
        if pid not in merged_map or p["score"] > merged_map[pid]["score"]:
            merged_map[pid] = p
    merged = sorted(
        merged_map.values(),
        key=lambda x: (-x["score"], -x.get("rrf_score", 0.0), x["id"]),
    )
    fused = mmr_select(merged, k=k)
    meta = {
        "used": True,
        "expanded_query": exp_q,
        "elapsed_ms": expanded.get("elapsed_ms", 0.0),
        "tokens_per_sec": expanded.get("tokens_per_sec", 0.0),
        "improved": bool(fused) and (fused[0]["score"] > top_score),
    }
    return fused, meta


def hybrid_synthesize(
    query: str,
    composed_frame: dict[str, Any],
    *,
    passages: list[dict[str, Any]] | None = None,
    decision: dict[str, Any] | None = None,
    facts: dict[str, Any] | None = None,
    dialogue_act: str = "lookup",
    style: str = "normal",
    effort: str = "auto",
    response_format: dict[str, Any] | None = None,
    cache_key_prefix: str = "",
    is_decision_goal: bool = False,
    engine: ThinkingEngine = ENGINE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 3: Grounded Qwen3.5-0.8B synthesis guarded by deterministic Fidelity Gate."""
    meta: dict[str, Any] = {
        "used": False,
        "model": engine.model_name,
        "effort": effort,
        "live": engine.is_available() if effort != "off" else False,
    }
    if effort == "off" or not meta["live"]:
        return composed_frame, meta

    if composed_frame.get("frame") == "policy_evidence":
        meta["skipped_reason"] = "verbatim_policy_evidence"
        return composed_frame, meta

    # Typed decisions and authored reference answers are final, including in deep
    # and schema modes. A paraphrase could reverse a boolean or swap an exception.
    if is_decision_goal:
        meta["skipped_reason"] = "authoritative_lkm_result"
        return composed_frame, meta

    slm_rf = (
        response_format
        if isinstance(response_format, dict)
        and response_format.get("type") == "json_schema"
        else None
    )
    slm_res = engine.slm_synthesize(
        query,
        passages=passages,
        decision=decision,
        facts=facts,
        reasons=composed_frame.get("reasons"),
        citations=composed_frame.get("citations"),
        dialogue_act=dialogue_act,
        style=style,
        effort="deep" if effort == "deep" else "fast",
        response_format=slm_rf,
        cache_key_prefix=cache_key_prefix,
    )
    if not slm_res:
        meta["skipped_reason"] = "slm_unavailable"
        return composed_frame, meta

    meta.update(
        {
            "used": True,
            "elapsed_ms": slm_res["elapsed_ms"],
            "tokens_per_sec": slm_res["tokens_per_sec"],
            "cached": slm_res["cached"],
            "fidelity_verified": slm_res["verified"],
            "fidelity_fallback": not slm_res["verified"],
            "violations": slm_res["violations"],
            "thinking_trace": slm_res["thinking_trace"],
            "slm_json_fulfilled": bool(slm_rf and slm_res["verified"]),
        }
    )
    if slm_res["verified"] and slm_res["text"]:
        return {**composed_frame, "text": slm_res["text"]}, meta
    # Fidelity Gate rejected an ungrounded number/date/decision -> seamlessly keep deterministic Composer!
    return composed_frame, meta


def start_thinking_server(
    *,
    auto_download: bool = False,
    wait_seconds: float = 30.0,
    progress_cb=None,
) -> dict[str, Any]:
    """Start local llama-server daemon if not already live."""
    if ENGINE.is_available(force=True):
        return {"started": False, "already_running": True, **ENGINE.status()}

    binary = ensure_llama_server_binary(progress_cb=progress_cb) if auto_download else find_llama_server()
    if not binary:
        raise RuntimeError(
            "llama-server not installed. Run `make thinking-setup` or `python -m logicfoundry.manage thinking setup`."
        )
    info = resolve_thinking_model()
    gguf = ensure_gguf_model(progress_cb=progress_cb) if auto_download else info["local_path"]
    if not gguf.exists() or gguf.stat().st_size < 10_000_000:
        raise RuntimeError(
            f"GGUF model not found at {gguf}. Run `make thinking-setup` to download {info['filename']}."
        )

    host, port = _parse_url_host_port(ENGINE.url)
    cmd = build_server_command(binary, gguf, host=host, port=port, alias=info["alias"])
    log_path = BASE / "llama-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "ab")
    env = dict(os.environ)
    # Ensure sibling shared libraries (libllama.dylib / .so) next to llama-server resolve cleanly
    bin_dir = str(binary.parent)
    if platform.system() == "Darwin":
        env["DYLD_LIBRARY_PATH"] = bin_dir + (":" + env["DYLD_LIBRARY_PATH"] if env.get("DYLD_LIBRARY_PATH") else "")
    else:
        env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=log_f,
        env=env,
        start_new_session=True,
    )
    (BASE / "llama-server.pid").write_text(str(proc.pid), encoding="utf-8")

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-500:]
            raise RuntimeError(f"llama-server exited early (code {proc.returncode}): {tail}")
        if ENGINE.is_available(force=True):
            return {"started": True, "pid": proc.pid, **ENGINE.status()}
        time.sleep(0.35)

    raise RuntimeError(f"Timed out waiting for llama-server on {ENGINE.url}")
