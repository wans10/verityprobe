"""JWE compact credential envelope. The process key is ephemeral and never exported."""

import base64
import json
import secrets
import time
from collections import OrderedDict

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def encode(b):
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def decode(s):
    b = base64.b64decode(s + "=" * (-len(s) % 4), altchars=b"-_", validate=True)
    if encode(b) != s:
        raise ValueError
    return b


PROTECTED = encode(b'{"alg":"RSA-OAEP-256","enc":"A256GCM"}')
OAEP = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)


class Tickets:
    def __init__(self):
        self._private = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        self.public = encode(
            self._private.public_key().public_bytes(
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        self.pending = OrderedDict()

    def offer(self):
        now = time.monotonic()
        while self.pending and next(iter(self.pending.values())) <= now:
            self.pending.popitem(last=False)
        if len(self.pending) >= 1024:
            raise ValueError
        nonce = secrets.token_urlsafe(24)
        self.pending[nonce] = now + 90
        return {"spki": self.public, "ticket": nonce}

    def consume(self, data):
        if (
            type(data) is not dict
            or set(data) != {"confirm", "credential", "ticket"}
            or data["confirm"] is not True
        ):
            raise ValueError
        if self.pending.pop(data["ticket"], 0) <= time.monotonic():
            raise ValueError
        aad, wrapped, iv, body, tag = data["credential"].split(".")
        if aad != PROTECTED:
            raise ValueError
        nonce = decode(iv)
        mac = decode(tag)
        if len(nonce) != 12 or len(mac) != 16:
            raise ValueError
        cek = self._private.decrypt(decode(wrapped), OAEP)
        if len(cek) != 32:
            raise ValueError
        inner = json.loads(AESGCM(cek).decrypt(nonce, decode(body) + mac, aad.encode("ascii")))
        if (
            type(inner) is not list
            or len(inner) not in (5, 6)
            or inner[0] != data["ticket"]
            or type(inner[4]) is not bool
        ):
            raise ValueError
        return {
            "host": inner[1],
            "model": inner[2],
            "key": inner[3],
            "contribute": inner[4],
            "protocol": inner[5] if len(inner) == 6 else "auto",
            "confirm": True,
        }
