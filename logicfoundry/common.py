"""Dependency-free helpers shared by the platform and the standalone ``lkm`` library.

Nothing in this module may import SQLAlchemy, FastAPI, cloud SDKs or document
parsers: the pip-installable ``lkm`` runtime imports it on hosts that only have
the small runtime dependency set (see ``pyproject.toml``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable

# Platform data directory. The platform creates it on startup (storage.py); the
# standalone library passes its own home directory where it needs one.
BASE = Path(os.getenv("LF_DATA", ".logicfoundry")).resolve()


def canonical(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_dotenv(env_path: Path | None = None) -> dict[str, str]:
    path = env_path or (Path(__file__).resolve().parents[1] / ".env")
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        return {}
    return out


def env_or_dotenv(
    name: str,
    default: str = "",
    *,
    reader: Callable[[], dict[str, str]] | None = None,
) -> str:
    """Return explicit os.environ value if present; otherwise fall back to repo .env."""
    if name in os.environ:
        return os.environ[name].strip()
    if os.getenv("LF_NO_DOTENV", "").strip().lower() not in ("1", "true", "yes"):
        val = (reader or read_dotenv)().get(name)
        if val is not None:
            return val.strip()
    return default


WORD_NUMBERS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90",
    "hundred": "100",
}


def normalize_number_text(text: str) -> str:
    low = (text or "").lower()
    for word, digit in WORD_NUMBERS.items():
        low = re.sub(r"\b" + word + r"\b", digit, low)
    return low
