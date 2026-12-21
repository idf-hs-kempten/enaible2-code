"""Settings password, stored as a salted scrypt hash in the local state.

The configured initial password is hashed at the first start; after that only the hash
counts.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path

from .cache import atomic_write_text

log = logging.getLogger(__name__)

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
MIN_LENGTH = 4


def hash_password(
    password: str, salt: bytes | None = None, *, n: int = SCRYPT_N, r: int = SCRYPT_R, p: int = SCRYPT_P
) -> dict[str, object]:
    salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return {
        "algo": "scrypt",
        "n": n,
        "r": r,
        "p": p,
        "salt": base64.b64encode(salt).decode(),
        "hash": base64.b64encode(digest).decode(),
    }


def verify_password(password: str, record: dict[str, object]) -> bool:
    try:
        if record.get("algo") != "scrypt":
            return False
        salt = base64.b64decode(str(record["salt"]))
        expected = base64.b64decode(str(record["hash"]))
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(str(record["n"])),
            r=int(str(record["r"])),
            p=int(str(record["p"])),
            dklen=len(expected),
        )
    except Exception:
        log.exception("Invalid password record")
        return False
    return hmac.compare_digest(digest, expected)


class PasswordStore:
    def __init__(self, path: Path, initial_password: str = "0000") -> None:
        self.path = Path(path)
        self._record = self._load()
        if self._record is None:
            self._record = hash_password(initial_password)
            self._save()
            log.info("Settings password initialised from BPS_SETTINGS_PASSWORD and hashed")

    def _load(self) -> dict[str, object] | None:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            record = doc.get("settings_password")
            return record if isinstance(record, dict) else None
        except FileNotFoundError:
            return None
        except Exception:
            log.warning("Password file %s unreadable", self.path, exc_info=True)
            return None

    def _save(self) -> None:
        doc: dict[str, object] = {}
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
        doc["settings_password"] = self._record
        try:
            atomic_write_text(self.path, json.dumps(doc, indent=2))
            self.path.chmod(0o600)
        except OSError:
            log.exception("Cannot save password")

    def check(self, password: str) -> bool:
        return self._record is not None and verify_password(password, self._record)

    def change(self, old: str, new: str) -> str:
        """Returns an error text, or ``""`` on success."""
        if not self.check(old):
            return "The current password is wrong."
        if len(new) < MIN_LENGTH:
            return f"The new password needs at least {MIN_LENGTH} characters."
        self._record = hash_password(new)
        self._save()
        return ""
