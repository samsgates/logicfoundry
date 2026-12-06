import os, subprocess, sys, time
from pathlib import Path


def _load_dotenv():
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()
from logicfoundry.manage import init, seed
from logicfoundry.thinking import (
    ENGINE as THINKING_ENGINE,
    build_server_command,
    find_llama_server,
    resolve_thinking_model,
    thinking_mode,
    _parse_url_host_port,
)


def main():
    init()
    seed()
    py = sys.executable
    commands = [
        ([py, "-m", "uvicorn", "logicfoundry.app:app", "--port", "8090"], None),
        ([py, "-m", "logicfoundry.jobs"], None),
        ([py, "-m", "uvicorn", "logicfoundry.fixture:app", "--port", "8091"], None),
        (["npm", "--prefix", "apps/web", "run", "dev", "--", "-H", "127.0.0.1"], None),
    ]
    if thinking_mode() != "off" and not THINKING_ENGINE.is_available(force=True):
        binary = find_llama_server()
        info = resolve_thinking_model()
        gguf = info["local_path"]
        if binary and gguf.exists() and gguf.stat().st_size > 10_000_000:
            import platform

            host, port = _parse_url_host_port(THINKING_ENGINE.url)
            cmd = build_server_command(binary, gguf, host=host, port=port, alias=info["alias"])
            env = dict(os.environ)
            bdir = str(binary.parent)
            if platform.system() == "Darwin":
                env["DYLD_LIBRARY_PATH"] = bdir + (
                    ":" + env["DYLD_LIBRARY_PATH"] if env.get("DYLD_LIBRARY_PATH") else ""
                )
            else:
                env["LD_LIBRARY_PATH"] = bdir + (
                    ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
                )
            print(f"[dev] Starting llama.cpp Thinking Engine ({info['name']}) on {host}:{port}", flush=True)
            commands.append((cmd, env))
        else:
            print(
                f"[dev] Thinking model ({info['name']}) not installed yet. Run `make thinking-setup` to enable SLM+LKM.",
                flush=True,
            )
    procs = []
    try:
        for cmd, env in commands:
            procs.append(subprocess.Popen(cmd, env=env))
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.wait()


if __name__ == "__main__":
    main()
