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


def main():
    init()
    seed()
    py = sys.executable
    commands = [
        [py, "-m", "uvicorn", "logicfoundry.app:app", "--port", "8090"],
        [py, "-m", "logicfoundry.jobs"],
        [py, "-m", "uvicorn", "logicfoundry.fixture:app", "--port", "8091"],
        ["npm", "--prefix", "apps/web", "run", "dev", "--", "-H", "127.0.0.1"],
    ]
    procs = []
    try:
        for cmd in commands:
            procs.append(subprocess.Popen(cmd))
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
