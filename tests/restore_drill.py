"""Verify offline restore to a new catalog and object path."""

import base64, os, pathlib, subprocess, sys, tempfile
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PrivateFormat,
    PublicFormat,
    NoEncryption,
)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        key = Ed25519PrivateKey.generate()
        env = {
            **os.environ,
            "LF_DATA": str(folder / "original"),
            "LF_SIGNING_KEY": base64.b64encode(
                key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
            ).decode(),
            "LF_PUBLIC_KEY": base64.b64encode(
                key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            ).decode(),
        }
        for k in ("DATABASE_URL", "LF_BUCKET"):
            env.pop(k, None)

        def execute(*args):
            return subprocess.check_output(
                [sys.executable, *args], env=env, text=True
            ).strip()

        execute("-m", "logicfoundry.manage", "seed")
        query = "from logicfoundry.storage import get,readblob; from logicfoundry.artifact import unpack; from logicfoundry.engine import evaluate; a=get('demo','aliases','equipment-intake:staging'); m,_=unpack(readblob('demo',a['digest'])); print(a['digest'],evaluate(m,'route_notice',{'elapsed_days':42,'verified_outage':True})['output'])"
        before = execute("-c", query)
        backup = str(folder / "snapshot.zip")
        execute("-m", "scripts.backup", "create", backup)
        env["LF_DATA"] = str(folder / "restored")
        execute("-m", "scripts.backup", "restore", backup)
        after = execute("-c", query)
        assert before == after
        print(
            "PASS isolated snapshot restoration, trusted signature verification and day-42 decision replay"
        )


if __name__ == "__main__":
    main()
