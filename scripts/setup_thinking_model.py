"""Download prebuilt llama.cpp (llama-server) and the THINKING_MODEL GGUF from .env,
then optionally start and benchmark it on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from logicfoundry.thinking import (
    ENGINE,
    ensure_gguf_model,
    ensure_llama_server_binary,
    resolve_thinking_model,
    start_thinking_server,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Install llama.cpp and download the configured THINKING_MODEL GGUF."
    )
    ap.add_argument("--model", default=None, help="Override THINKING_MODEL from .env")
    ap.add_argument("--quant", default=None, help="Override THINKING_QUANT (default Q4_K_M)")
    ap.add_argument("--start", action="store_true", help="Start llama-server after setup")
    ap.add_argument("--benchmark", action="store_true", help="Run a quick CPU speed test")
    args = ap.parse_args()

    info = resolve_thinking_model(args.model, args.quant)
    print(f"Configured THINKING_MODEL: {info['name']} ({info['quant']})", flush=True)
    print(f"Target GGUF: {info['local_path']}", flush=True)

    binary = ensure_llama_server_binary(progress_cb=lambda m: print(m, flush=True))
    print(f"llama-server ready: {binary}", flush=True)

    gguf = ensure_gguf_model(args.model, args.quant, progress_cb=lambda m: print(m, flush=True))
    print(f"GGUF ready: {gguf} ({gguf.stat().st_size / 1e6:.1f} MB)", flush=True)

    if args.start or args.benchmark:
        st = start_thinking_server(auto_download=False, progress_cb=lambda m: print(m, flush=True))
        print("Server status:", json.dumps(st, indent=2), flush=True)
    if args.benchmark:
        bench = ENGINE.benchmark()
        print("CPU Benchmark:", json.dumps(bench, indent=2), flush=True)


if __name__ == "__main__":
    main()
