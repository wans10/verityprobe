"""Offline maintainer tool. Input is the reviewed, coded export only."""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

KEY = Path.home() / ".local/share/verityprobe-publisher/signing.key"


def keyfile(create=False):
    if create:
        KEY.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with os.fdopen(os.open(KEY, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
            f.write(Ed25519PrivateKey.generate().private_bytes_raw())
    if KEY.is_symlink() or not KEY.is_file() or (os.name != "nt" and KEY.stat().st_mode & 0o077):
        raise ValueError("Missing or unprotected signing key")
    return Ed25519PrivateKey.from_private_bytes(KEY.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    if args.initialize:
        key = keyfile(True)
        print("Public key", key.public_key().public_bytes_raw().hex())
        return
    if not args.input or not args.output or not args.version:
        parser.error("Pass --input, --output and --version")
    from verityprobe.library import canonical, decode_release, validate_for_signing
    from verityprobe.public_registry import _unique

    data = json.loads(args.input.read_bytes(), object_pairs_hook=_unique)
    if set(data) != {"pack", "profiles"}:
        raise ValueError("Unexpected fields")
    payload = {
        **data,
        "format": 1,
        "version": args.version,
        "released": datetime.now(UTC).date().isoformat(),
    }
    validate_for_signing(payload)
    key = keyfile()
    raw = canonical({"payload": payload, "signature": key.sign(canonical(payload)).hex()})
    verified = decode_release(raw)
    with args.output.open("xb") as f:
        f.write(raw)
    print(f"Signed release {verified.version}: {len(verified.profiles)} profiles")


if __name__ == "__main__":
    main()
