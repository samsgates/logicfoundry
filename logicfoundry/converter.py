"""Short-lived CPU document worker. Receives source bytes over stdin, no store credentials."""

import json, os, sys


def main():
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (480, 500))
        resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
        resource.setrlimit(resource.RLIMIT_NOFILE, (192, 192))
        # Keep enough address space for LibreOffice and OCR shared libraries.
        resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    except ImportError:
        pass
    from .documents import extract

    try:
        data = sys.stdin.buffer.read(50 * 1024**2 + 1)
        blocks = extract(sys.argv[1], data)
        sys.stdout.write(json.dumps({"blocks": blocks}))
    except Exception as e:
        sys.stdout.write(json.dumps({"error": str(e)[:240] or type(e).__name__}))
        sys.exit(2)


if __name__ == "__main__":
    main()
