"""Build the signed sample model used by the lkm library guide and tests.

    .venv/bin/python scripts/build_sample_lkm.py [OUT_DIR]

Writes OUT_DIR/desk-loans.lkm and OUT_DIR/desk-loans.pub (default examples/lkm).
A fresh Ed25519 key signs the file and its private half is thrown away, so the
sample can be verified with the published .pub file but never re-signed.
Needs the platform environment (requirements.lock), not just the library.
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, NoEncryption

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCE_LINES = [
    "Laptops may be borrowed by staff for up to 14 calendar days. "
    "Renewals require desk approval before day 14.",
    "Projectors may be borrowed for up to 7 calendar days with an approved booking.",
    "Late return procedure requires notifying the equipment desk immediately, "
    "returning the hardware within 48 hours, and signing the intake log.",
    "For dispatch, if priority is at most 3, return ordinary.",
    "For dispatch, if priority is above 3, return expedited.",
    "Service desk means the equipment support team.",
]


def build(out_dir: Path) -> tuple[Path, Path]:
    key = Ed25519PrivateKey.generate()
    os.environ["LF_SIGNING_KEY"] = base64.b64encode(
        key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    ).decode()
    os.environ["LF_KEY_ID"] = "sample-desk-loans"

    from logicfoundry.artifact import pack, public_key_b64
    from logicfoundry.nlu import train_nlu
    from logicfoundry.okf import local_compile_okf, okf_candidates
    from logicfoundry.rank import build_tfidf_index, train_reranker
    from logicfoundry.teacher import compile_knowledge

    raw_blocks = [
        {"id": str(i + 1), "text": text, "locator": {"line": i + 1}}
        for i, text in enumerate(SOURCE_LINES)
    ]
    # Same local OKF compiler the platform uses for an uploaded text document.
    okf = local_compile_okf("desk-loans.txt", raw_blocks)
    cands = okf_candidates(okf["meta"], okf["blocks"], raw_blocks)
    model = {
        "format": "lkm/2.0",
        "fields": cands["fields"],
        "goals": cands["goals"],
        "rules": cands["rules"],
        "blocks": okf["blocks"],
        "aliases": cands["aliases"],
        "tools": {},
        "issues": [],
        "examples": [],
    }
    model["examples"] = [
        {"goal": "dispatch", "facts": {"priority": p}, "status": "answered"}
        for p in (2, 3, 5)
    ]
    comp = compile_knowledge(model, use_deepseek=False)
    nlu = train_nlu(model, comp)
    tfidf = build_tfidf_index(model["blocks"], comp["questions_by_block"])
    reranker = train_reranker(model["blocks"], comp["questions_by_block"], tfidf)
    raw = pack(
        model,
        extras={
            "graph": comp["graph"],
            "questions_by_block": comp["questions_by_block"],
            "answers": comp["answers"],
            "templates": comp["rule_templates"],
            "auto_tests": comp["auto_tests"],
            "nlu": nlu,
            "tfidf": tfidf,
            "reranker": reranker,
        },
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    lkm_path = out_dir / "desk-loans.lkm"
    pub_path = out_dir / "desk-loans.pub"
    lkm_path.write_bytes(raw)
    pub_path.write_text(public_key_b64(key.public_key()) + "\n", encoding="utf-8")
    del os.environ["LF_SIGNING_KEY"]
    return lkm_path, pub_path


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "examples" / "lkm"
    for p in build(target):
        print(p)
