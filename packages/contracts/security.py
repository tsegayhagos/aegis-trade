from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

import pyotp
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import BaseModel, Field

from packages.contracts.models import TradeIntent


def _canonical_intent_bytes(intent: TradeIntent) -> bytes:
    """Serialize TradeIntent fields deterministically excluding the signature itself."""
    payload = {
        "intent_id": intent.intent_id,
        "proposal_id": intent.proposal_id,
        "account_id": intent.account_id,
        "strategy_id": intent.strategy_id,
        "symbol": intent.symbol,
        "direction": intent.direction.value,
        "order_type": intent.order_type,
        "volume_lots": round(intent.volume_lots, 4),
        "entry_price": round(intent.entry_price, 6),
        "stop_loss": round(intent.stop_loss, 6),
        "take_profit": round(intent.take_profit, 6),
        "magic_number": intent.magic_number,
        "nonce": intent.nonce,
        "issued_at": intent.issued_at.astimezone(timezone.utc).isoformat(),
        "expires_at": intent.expires_at.astimezone(timezone.utc).isoformat(),
        "max_lot_bound": round(intent.max_lot_bound, 4),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


class IntentCrypto:
    """Asymmetric Ed25519 signer and verifier for zero-trust trade execution."""

    def __init__(self, private_key: Ed25519PrivateKey | None = None) -> None:
        self._private_key = private_key or Ed25519PrivateKey.generate()
        self._public_key = self._private_key.public_key()

    @property
    def public_key_b64(self) -> str:
        raw = self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return base64.b64encode(raw).decode("ascii")

    def sign_intent(self, intent: TradeIntent) -> TradeIntent:
        sig = self._private_key.sign(_canonical_intent_bytes(intent))
        return intent.model_copy(
            update={"signature": base64.b64encode(sig).decode("ascii")}
        )

    @staticmethod
    def verify_intent(intent: TradeIntent, public_key_b64: str) -> bool:
        if not intent.signature:
            return False
        try:
            pub_raw = base64.b64decode(public_key_b64)
            pub_key = Ed25519PublicKey.from_public_bytes(pub_raw)
            sig = base64.b64decode(intent.signature)
            pub_key.verify(sig, _canonical_intent_bytes(intent))
            return True
        except Exception:
            return False


class NonceRegistry:
    """In-memory replay protection cache with automatic TTL cleanup."""

    def __init__(self, default_ttl_seconds: int = 300) -> None:
        self._seen: dict[str, float] = {}
        self._default_ttl = default_ttl_seconds

    def consume(self, nonce: str, ttl_seconds: int | None = None) -> bool:
        now = time.monotonic()
        self._prune(now)
        if nonce in self._seen:
            return False
        self._seen[nonce] = now + (ttl_seconds or self._default_ttl)
        return True

    def _prune(self, now: float) -> None:
        expired = [k for k, exp in self._seen.items() if exp <= now]
        for k in expired:
            del self._seen[k]


class SecretVault:
    """Envelope AES-256-GCM encryption for broker tokens and optional user API keys."""

    def __init__(self, master_key: bytes | None = None) -> None:
        self._key = master_key or AESGCM.generate_key(bit_length=256)
        if len(self._key) != 32:
            raise ValueError("AES-256-GCM master key must be 32 bytes")
        self._aesgcm = AESGCM(self._key)

    def encrypt(self, plaintext: str, aad: str = "") -> str:
        nonce = os.urandom(12)
        ct = self._aesgcm.encrypt(
            nonce, plaintext.encode("utf-8"), aad.encode("utf-8")
        )
        return base64.b64encode(nonce + ct).decode("ascii")

    def decrypt(self, token_b64: str, aad: str = "") -> str:
        raw = base64.b64decode(token_b64)
        nonce, ct = raw[:12], raw[12:]
        pt = self._aesgcm.decrypt(nonce, ct, aad.encode("utf-8"))
        return pt.decode("utf-8")


class AuditEntry(BaseModel):
    seq: int
    timestamp: datetime
    actor: str
    action: str
    resource_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


class AuditLedger:
    """Append-only SHA-256 hash-chained audit trail for regulatory & security forensics."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    @property
    def entries(self) -> list[AuditEntry]:
        return list(self._entries)

    def record(
        self,
        actor: str,
        action: str,
        resource_id: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        seq = len(self._entries) + 1
        ts = datetime.now(timezone.utc)
        prev_hash = self._entries[-1].entry_hash if self._entries else "0" * 64
        payload = {
            "seq": seq,
            "timestamp": ts.isoformat(),
            "actor": actor,
            "action": action,
            "resource_id": resource_id,
            "details": details or {},
            "prev_hash": prev_hash,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        entry = AuditEntry(
            seq=seq,
            timestamp=ts,
            actor=actor,
            action=action,
            resource_id=resource_id,
            details=details or {},
            prev_hash=prev_hash,
            entry_hash=digest,
        )
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> bool:
        expected_prev = "0" * 64
        for entry in self._entries:
            if entry.prev_hash != expected_prev:
                return False
            payload = {
                "seq": entry.seq,
                "timestamp": entry.timestamp.isoformat(),
                "actor": entry.actor,
                "action": entry.action,
                "resource_id": entry.resource_id,
                "details": entry.details,
                "prev_hash": entry.prev_hash,
            }
            recomputed = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
            if recomputed != entry.entry_hash:
                return False
            expected_prev = entry.entry_hash
        return True


class TwoFactorAuth:
    """TOTP 2FA helper for login and sensitive live-execution approvals."""

    @staticmethod
    def generate_secret() -> str:
        return pyotp.random_base32()

    @staticmethod
    def current_code(secret: str) -> str:
        return pyotp.TOTP(secret).now()

    @staticmethod
    def verify_code(secret: str, code: str) -> bool:
        return pyotp.TOTP(secret).verify(code, valid_window=1)
