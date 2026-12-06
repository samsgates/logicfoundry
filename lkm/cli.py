"""``lkm`` command line: inspect, verify, query and serve exported .lkm files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .llm import DEFAULT_MODEL, DEFAULT_OLLAMA_MODEL, LLM, LlamaCppServer
from .model import LKM, LKMError


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _load(args: argparse.Namespace, path: str, name: str | None = None) -> LKM:
    return LKM.load(
        path,
        name=name,
        public_key=args.public_key,
        verify=not args.no_verify,
    )


def _llm_from_args(args: argparse.Namespace) -> tuple[LLM | None, LlamaCppServer | None]:
    kind = args.llm
    thinking = args.thinking
    api_key = args.llm_api_key or os.getenv("LKM_LLM_API_KEY")
    if kind == "none" or thinking == "off":
        return None, None
    if kind == "managed":
        server = LlamaCppServer(
            args.llm_model or DEFAULT_MODEL,
            host="127.0.0.1",
            port=args.llm_port,
            home=args.home,
            ctx_size=args.llm_ctx,
            thinking=thinking,
            auto_download=not args.no_download,
            progress=lambda m: print(m, file=sys.stderr),
        )
        try:
            return server.start(), server
        except Exception as exc:  # degrade to pure LKM rather than refuse to serve
            print(
                f"warning: could not start the paired LLM ({exc}). Using deterministic LKM answers only.",
                file=sys.stderr,
            )
            return None, None
    if kind == "llamacpp":
        return LLM.llamacpp(args.llm_url or "http://127.0.0.1:8092", args.llm_model, thinking=thinking), None
    if kind == "ollama":
        return (
            LLM.ollama(
                args.llm_model or DEFAULT_OLLAMA_MODEL,
                base_url=args.llm_url or "http://127.0.0.1:11434",
                thinking=thinking,
            ),
            None,
        )
    if kind == "openai":
        if not args.llm_url or not args.llm_model:
            raise SystemExit("--llm openai needs --llm-url and --llm-model")
        return (
            LLM.openai_compatible(args.llm_url, args.llm_model, api_key=api_key, thinking=thinking),
            None,
        )
    raise SystemExit(f"Unknown --llm {kind}")


def _add_trust(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--public-key",
        default=None,
        help="Ed25519 public key (base64, PEM or file path). Default: $LKM_PUBLIC_KEY",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the signature check (hashes are still checked). Not for production.",
    )


def _add_llm(p: argparse.ArgumentParser, default: str) -> None:
    g = p.add_argument_group("paired small LLM")
    g.add_argument(
        "--llm",
        choices=["managed", "llamacpp", "ollama", "openai", "none"],
        default=os.getenv("LKM_LLM", default),
        help="managed: download and run llama.cpp + Qwen3 here; llamacpp: an existing "
        "llama-server; ollama: an Ollama server; openai: any OpenAI-compatible URL; "
        f"none: deterministic LKM only (default: {default})",
    )
    g.add_argument("--llm-model", default=os.getenv("LKM_LLM_MODEL"), help="Model name or GGUF spec")
    g.add_argument("--llm-url", default=os.getenv("LKM_LLM_URL"), help="Base URL of the LLM server")
    g.add_argument("--llm-api-key", default=None, help="API key for --llm openai (or $LKM_LLM_API_KEY)")
    g.add_argument("--llm-port", type=int, default=8092, help="Port for --llm managed (default 8092)")
    g.add_argument("--llm-ctx", type=int, default=4096, help="Context size for --llm managed")
    g.add_argument("--home", default=None, help="Download cache (default $LKM_HOME or ~/.cache/lkm)")
    g.add_argument("--no-download", action="store_true", help="Never download binaries or weights")
    g.add_argument(
        "--thinking",
        choices=["auto", "fast", "deep", "off"],
        default=os.getenv("LKM_THINKING", "auto"),
        help="Default LLM effort (default auto)",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lkm",
        description="Run LogicFoundry Logical Knowledge Models (.lkm) outside the platform.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="Show goals, fields and metadata")
    p.add_argument("file")
    _add_trust(p)

    p = sub.add_parser("verify", help="Check signature and hashes, then re-run the packed examples")
    p.add_argument("file")
    _add_trust(p)

    p = sub.add_parser("eval", help="Evaluate one decision goal with JSON facts")
    p.add_argument("file")
    p.add_argument("--goal", required=True)
    p.add_argument("--facts", default="{}", help='JSON object, e.g. \'{"days": 10}\'')
    p.add_argument("--as-of", default=None)
    _add_trust(p)

    p = sub.add_parser("retrieve", help="Show ranked knowledge passages for a query")
    p.add_argument("file")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    _add_trust(p)

    p = sub.add_parser("ask", help="Answer one question")
    p.add_argument("file")
    p.add_argument("question")
    p.add_argument("--json", action="store_true", help="Print the full answer record")
    _add_trust(p)
    _add_llm(p, "none")

    p = sub.add_parser("chat", help="Interactive chat in the terminal")
    p.add_argument("file")
    _add_trust(p)
    _add_llm(p, "none")

    p = sub.add_parser("serve", help="Serve one or more .lkm files over an OpenAI-compatible API")
    p.add_argument("files", nargs="+", help="model.lkm or name=model.lkm")
    p.add_argument("--host", default=os.getenv("LKM_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("LKM_PORT", "8095")))
    p.add_argument(
        "--api-key",
        action="append",
        default=[k for k in os.getenv("LKM_API_KEYS", "").split(",") if k],
        help="Require this bearer key (repeatable; or $LKM_API_KEYS comma-separated)",
    )
    p.add_argument("--cors", action="append", default=[], help="Allowed browser origin (repeatable)")
    p.add_argument("--strict-model-names", action="store_true")
    p.add_argument("--strict-system", action="store_true")
    _add_trust(p)
    _add_llm(p, "managed")

    p = sub.add_parser("llm", help="Manage the local llama.cpp + Qwen3 model")
    p.add_argument("action", choices=["setup", "status", "models"])
    p.add_argument("--llm-model", default=os.getenv("LKM_LLM_MODEL", DEFAULT_MODEL))
    p.add_argument("--home", default=None)
    p.add_argument("--llm-port", type=int, default=8092)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (LKMError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.cmd == "llm":
        server = LlamaCppServer(
            args.llm_model, home=args.home, port=args.llm_port,
            progress=lambda m: print(m, file=sys.stderr),
        )
        if args.action == "models":
            print("\n".join(LlamaCppServer.known_models()))
        elif args.action == "setup":
            _print({k: str(v) for k, v in server.install().items()})
        else:
            _print(server.llm.status())
        return 0

    if args.cmd == "serve":
        models = []
        for spec in args.files:
            name, _, path = spec.rpartition("=") if "=" in spec else (None, "", spec)
            models.append(_load(args, path, name or None))
        llm, managed = _llm_from_args(args)
        from .server import serve

        try:
            print(
                f"Serving {', '.join(m.name for m in models)} on http://{args.host}:{args.port}/v1 "
                f"(LLM: {llm.engine.model_name if llm else 'none'})",
                file=sys.stderr,
            )
            serve(
                models,
                host=args.host,
                port=args.port,
                llm=llm,
                api_keys=args.api_key,
                cors_origins=args.cors,
                strict_model_names=args.strict_model_names,
                strict_system=args.strict_system,
            )
        finally:
            if managed:
                managed.stop()
        return 0

    model = _load(args, args.file)
    if args.cmd == "info":
        _print(model.info())
    elif args.cmd == "verify":
        report = model.self_test()
        _print(
            {
                "signature": "verified" if model.signature_verified else "skipped",
                "integrity": "verified",
                "digest": model.digest,
                "examples": {k: report[k] for k in ("passed", "total", "qualified")},
                "failed": [c for c in report.get("cases", []) if not c["passed"]],
            }
        )
        return 0 if report["qualified"] else 1
    elif args.cmd == "eval":
        _print(model.evaluate(args.goal, json.loads(args.facts), as_of=args.as_of))
    elif args.cmd == "retrieve":
        _print(model.retrieve(args.query, limit=args.limit))
    elif args.cmd in ("ask", "chat"):
        llm, managed = _llm_from_args(args)
        try:
            if args.cmd == "ask":
                ans = model.ask(args.question, llm=llm)
                if args.json:
                    _print(ans.to_dict())
                else:
                    print(ans.text)
            else:
                _repl(model, llm)
        finally:
            if managed:
                managed.stop()
    return 0


def _repl(model: LKM, llm: LLM | None) -> None:
    print(f"{model.name} ({model.format}). Goals: {', '.join(model.goals) or 'none'}.")
    print("Type a question. /reset clears the conversation, /quit exits.")
    history: list[dict[str, str]] = []
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        if q in ("/quit", "/exit"):
            return
        if q == "/reset":
            history = []
            continue
        history.append({"role": "user", "content": q})
        ans = model.chat(history[-20:], llm=llm)
        history.append({"role": "assistant", "content": ans.text})
        print(f"lkm> {ans.text}\n")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
