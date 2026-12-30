import json
import os

from credential import OAEP, PROTECTED, decode, encode
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def sealed(offer, data):
    pub = serialization.load_der_public_key(decode(offer["spki"]))
    cek = os.urandom(32)
    iv = os.urandom(12)
    body = json.dumps(
        [
            offer["ticket"],
            data["host"],
            data["model"],
            data["key"],
            data.get("contribute", False),
            data.get("protocol", "auto"),
        ]
    ).encode()
    ciphertext = AESGCM(cek).encrypt(iv, body, PROTECTED.encode())
    wrapped = pub.encrypt(cek, OAEP)
    credential = ".".join(
        [
            PROTECTED,
            encode(wrapped),
            encode(iv),
            encode(ciphertext[:-16]),
            encode(ciphertext[-16:]),
        ]
    )
    return {
        **{
            k: v
            for k, v in data.items()
            if k not in {"key", "host", "model", "contribute", "protocol"}
        },
        "ticket": offer["ticket"],
        "credential": credential,
    }
