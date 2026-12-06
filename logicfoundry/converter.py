"""Short-lived CPU document worker. Receives source bytes over stdin, no store credentials."""

import json, os, sys


def main():
    try:
        import resource

        for lim, soft, hard in [
            (resource.RLIMIT_CPU, 480, 500),
            (resource.RLIMIT_FSIZE, 128 * 1024**2, 128 * 1024**2),
            (resource.RLIMIT_NOFILE, 192, 192),
            # Keep enough address space for LibreOffice and OCR shared libraries.
            (resource.RLIMIT_AS, 4 * 1024**3, 4 * 1024**3),
        ]:
            try:
                cur_soft, cur_hard = resource.getrlimit(lim)
                if cur_hard != resource.RLIM_INFINITY:
                    hard = min(hard, cur_hard)
                    soft = min(soft, hard)
                resource.setrlimit(lim, (soft, hard))
            except (ValueError, OSError):
                pass
    except ImportError:
        pass
    from .documents import extract
    from .datasets import max_input_bytes

    try:
        data = sys.stdin.buffer.read(max_input_bytes() + 1)
        mapping = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
        blocks = extract(sys.argv[1], data, mapping)
        sys.stdout.write(json.dumps({"blocks": blocks}))
    except Exception as e:
        sys.stdout.write(json.dumps({"error": str(e)[:240] or type(e).__name__}))
        sys.exit(2)


if __name__ == "__main__":
    main()
