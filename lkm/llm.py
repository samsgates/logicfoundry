"""Small language models that can be paired with an LKM.

The LKM is always the source of truth. The paired model only helps with
language: it resolves ambiguous questions, rewrites weak searches and turns
verified evidence into fluent prose. Every sentence it writes passes the
LogicFoundry Fidelity Gate (each number, date, ID and decision value must
appear in the evidence), and the deterministic LKM answer is used whenever the
model is unreachable, slow or wrong.

Any server that speaks the OpenAI Chat Completions API works:

* ``LlamaCppServer`` downloads llama.cpp and a Qwen3 GGUF and runs them for you.
* ``LLM.llamacpp()`` connects to a ``llama-server`` you already run.
* ``LLM.ollama()`` connects to Ollama.
* ``LLM.openai_compatible()`` connects to vLLM, LM Studio, SGLang, TGI or a hosted API.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from logicfoundry.thinking import (
    KNOWN_THINKING_MODELS,
    ThinkingEngine,
    build_server_command,
    ensure_gguf_model,
    ensure_llama_server_binary,
    find_llama_server,
    resolve_thinking_model,
)

DEFAULT_MODEL = "Qwen3-1.7B"
DEFAULT_QUANT = "Q4_K_M"
DEFAULT_OLLAMA_MODEL = "qwen3:1.7b"
THINKING_MODES = ("auto", "fast", "deep", "off")


def default_home() -> Path:
    """Where the library keeps downloaded binaries and GGUF files (``LKM_HOME``)."""
    env = os.getenv("LKM_HOME")
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.getenv("XDG_CACHE_HOME")
    return (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "lkm"


class LLM:
    """A small language model reachable over the OpenAI Chat Completions API.

    ``thinking`` sets the default effort: ``auto`` (use the model only where it
    helps), ``fast`` (always polish answers, no reasoning trace), ``deep`` (allow
    a bounded reasoning trace) or ``off`` (pure LKM). A request can override it.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        flavor: str = "openai",
        thinking: str = "auto",
        timeout_scale: float = 1.0,
        headers: dict[str, str] | None = None,
        transport: Any = None,
    ) -> None:
        if thinking not in THINKING_MODES:
            raise ValueError(f"thinking must be one of {THINKING_MODES}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.thinking = thinking
        self.engine = ThinkingEngine(
            self.base_url,
            model=model,
            api_key=api_key,
            mode=thinking,
            flavor=flavor,
            timeout_scale=timeout_scale,
            headers=headers,
            transport=transport,
        )

    # -- constructors -----------------------------------------------------
    @classmethod
    def openai_compatible(
        cls,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        thinking: str = "auto",
        timeout_scale: float = 2.0,
        **kw: Any,
    ) -> "LLM":
        """vLLM, LM Studio, SGLang, TGI, LocalAI or a hosted OpenAI-compatible API."""
        return cls(
            base_url,
            model,
            api_key=api_key,
            flavor="openai",
            thinking=thinking,
            timeout_scale=timeout_scale,
            **kw,
        )

    @classmethod
    def ollama(
        cls,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        base_url: str = "http://127.0.0.1:11434",
        thinking: str = "auto",
        timeout_scale: float = 2.0,
        **kw: Any,
    ) -> "LLM":
        """A model pulled with ``ollama pull`` (default ``qwen3:1.7b``)."""
        return cls(
            base_url,
            model,
            flavor="openai",
            thinking=thinking,
            timeout_scale=timeout_scale,
            **kw,
        )

    @classmethod
    def llamacpp(
        cls,
        base_url: str = "http://127.0.0.1:8092",
        model: str | None = None,
        *,
        thinking: str = "auto",
        **kw: Any,
    ) -> "LLM":
        """A ``llama-server`` you already run (gets llama.cpp prompt-cache tuning)."""
        return cls(base_url, model or DEFAULT_MODEL, flavor="llamacpp", thinking=thinking, **kw)

    @classmethod
    def from_engine(cls, engine: ThinkingEngine) -> "LLM":
        """Wrap an existing ThinkingEngine (the platform's env-configured one, for example)."""
        obj = cls.__new__(cls)
        obj.base_url = engine.url
        obj.model = engine.model_name
        obj.thinking = engine.mode
        obj.engine = engine
        return obj

    # -- status -----------------------------------------------------------
    def is_available(self, *, force: bool = False) -> bool:
        return self.engine.is_available(force=force)

    def status(self) -> dict[str, Any]:
        return {
            "model": self.engine.model_name,
            "url": self.engine.url,
            "flavor": self.engine.flavor,
            "thinking": self.engine.mode,
            "live": self.is_available(force=True),
        }

    def benchmark(self) -> dict[str, Any]:
        return self.engine.benchmark()

    def close(self) -> None:
        self.engine.close()

    def __repr__(self) -> str:
        return f"LLM(model={self.model!r}, url={self.base_url!r}, flavor={self.engine.flavor!r})"


class LlamaCppServer:
    """Download and run llama.cpp's ``llama-server`` with a small GGUF model.

    Defaults to Qwen3-1.7B (Q4_K_M, about 1.1 GB) on CPU. ``model`` also accepts a
    known name (``Qwen3-0.6B``, ``Qwen3-4B``, ``Qwen3.5-0.8B``...), a Hugging Face
    ``org/repo:QUANT`` spec or a path to a local ``.gguf`` file.

        with LlamaCppServer() as llm:
            print(model.ask("How long can staff borrow a laptop?", llm=llm).text)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        quant: str = DEFAULT_QUANT,
        *,
        host: str = "127.0.0.1",
        port: int = 8092,
        home: str | Path | None = None,
        ctx_size: int = 4096,
        threads: int | None = None,
        auto_download: bool = True,
        thinking: str = "auto",
        extra_args: list[str] | None = None,
        progress: Callable[[str], None] | None = print,
    ) -> None:
        self.model = model
        self.quant = quant
        self.host = host
        self.port = port
        self.home = Path(home).expanduser().resolve() if home else default_home()
        self.ctx_size = ctx_size
        self.threads = threads
        self.auto_download = auto_download
        self.thinking = thinking
        self.extra_args = list(extra_args or [])
        self.progress = progress
        self.process: subprocess.Popen | None = None
        self._log = None
        info = resolve_thinking_model(model, quant, self.home / "models")
        self.alias = info["alias"]
        self.llm = LLM.llamacpp(f"http://{host}:{port}", self.alias, thinking=thinking)

    @staticmethod
    def known_models() -> list[str]:
        return sorted(v["prefix"] for v in KNOWN_THINKING_MODELS.values())

    def install(self) -> dict[str, Path]:
        """Download the llama-server binary and the GGUF weights if missing."""
        binary = ensure_llama_server_binary(progress_cb=self.progress, home=self.home)
        gguf = ensure_gguf_model(
            self.model, self.quant, progress_cb=self.progress, models_dir=self.home / "models"
        )
        return {"binary": binary, "gguf": gguf}

    def _paths(self) -> tuple[Path, Path]:
        if self.auto_download:
            p = self.install()
            return p["binary"], p["gguf"]
        binary = find_llama_server(self.home)
        if not binary:
            raise RuntimeError(
                "llama-server not found. Install llama.cpp, set LF_LLAMA_SERVER, "
                "or run `lkm llm setup`."
            )
        gguf = resolve_thinking_model(self.model, self.quant, self.home / "models")["local_path"]
        if not gguf.exists():
            raise RuntimeError(f"GGUF model not found at {gguf}. Run `lkm llm setup`.")
        return binary, gguf

    def start(self, *, wait_seconds: float = 120.0) -> LLM:
        """Start the server (or reuse one already answering on host:port) and return its LLM."""
        if self.llm.is_available(force=True):
            return self.llm
        binary, gguf = self._paths()
        cmd = build_server_command(
            binary,
            gguf,
            host=self.host,
            port=self.port,
            alias=self.alias,
            ctx_size=self.ctx_size,
            threads=self.threads,
        ) + self.extra_args
        self.home.mkdir(parents=True, exist_ok=True)
        log_path = self.home / f"llama-server-{self.port}.log"
        self._log = open(log_path, "ab")
        env = dict(os.environ)
        lib_var = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
        env[lib_var] = str(binary.parent) + (":" + env[lib_var] if env.get(lib_var) else "")
        if self.progress:
            self.progress(f"Starting llama-server with {gguf.name} on {self.host}:{self.port}...")
        self.process = subprocess.Popen(
            cmd, stdout=self._log, stderr=self._log, env=env, start_new_session=True
        )
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-600:]
                self.stop()
                raise RuntimeError(
                    f"llama-server exited early (code {self.process.returncode}): {tail}"
                )
            if self.llm.is_available(force=True):
                return self.llm
            time.sleep(0.4)
        self.stop()
        raise RuntimeError(f"Timed out waiting for llama-server on {self.host}:{self.port}")

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        if self._log is not None:
            self._log.close()
            self._log = None
        self.llm.engine.invalidate_health()

    def __enter__(self) -> LLM:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()
