"""Print a public/private signing key pair to two NEW files with private permissions."""

import os, base64, argparse
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    PrivateFormat,
    NoEncryption,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    d = ap.parse_args().directory
    os.mkdir(d, 0o700)
    key = Ed25519PrivateKey.generate()
    for name, b in [
        (
            "signing.key",
            key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()),
        ),
        (
            "verification.pub",
            key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
        ),
    ]:
        with os.fdopen(
            os.open(os.path.join(d, name), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
            "wb",
        ) as f:
            f.write(base64.b64encode(b) + b"\n")


if __name__ == "__main__":
    main()
