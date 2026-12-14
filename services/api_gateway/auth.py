from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from uuid import uuid4

from pydantic import BaseModel, Field

from packages.contracts.security import SecretVault, TwoFactorAuth


class UserRecord(BaseModel):
    user_id: str = Field(default_factory=lambda: f"usr_{uuid4().hex[:10]}")
    email: str
    full_name: str
    role: str = "TRADER"  # TRADER | CREATOR | ADMIN
    password_hash: str
    totp_secret_enc: str | None = None
    totp_enabled: bool = False
    telegram_chat_id: str | None = None
    plan_tier: str = "PRO"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuthService:
    """
    Zero-Trust Authentication & 2FA service:
      - PBKDF2-HMAC-SHA256 (310,000 iterations) per-user salted password hashing
      - HMAC-SHA256 signed bearer tokens with expiry
      - Encrypted TOTP 2FA secrets via SecretVault (AES-256-GCM)
    """

    def __init__(
        self,
        vault: SecretVault | None = None,
        token_secret: bytes | None = None,
    ) -> None:
        self.vault = vault or SecretVault()
        self._token_secret = token_secret or os.urandom(32)
        self.users_by_email: dict[str, UserRecord] = {}
        self.users_by_id: dict[str, UserRecord] = {}

    @staticmethod
    def hash_password(password: str) -> str:
        salt = os.urandom(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)
        return f"pbkdf2_sha256$310000${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"

    @staticmethod
    def verify_password(password: str, stored_hash: str) -> bool:
        try:
            algo, iters_s, salt_b64, dk_b64 = stored_hash.split("$")
            if algo != "pbkdf2_sha256":
                return False
            salt = base64.b64decode(salt_b64)
            expected = base64.b64decode(dk_b64)
            actual = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, int(iters_s)
            )
            return hmac.compare_digest(actual, expected)
        except Exception:
            return False

    def register(
        self,
        email: str,
        password: str,
        full_name: str,
        role: str = "TRADER",
    ) -> UserRecord:
        norm = email.strip().lower()
        if norm in self.users_by_email:
            raise ValueError("Email already registered")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters")
        rec = UserRecord(
            email=norm,
            full_name=full_name.strip(),
            role=role,
            password_hash=self.hash_password(password),
        )
        self.users_by_email[norm] = rec
        self.users_by_id[rec.user_id] = rec
        return rec

    def authenticate(
        self,
        email: str,
        password: str,
        totp_code: str | None = None,
    ) -> UserRecord:
        rec = self.users_by_email.get(email.strip().lower())
        if not rec or not self.verify_password(password, rec.password_hash):
            raise PermissionError("Invalid email or password")
        if rec.totp_enabled:
            if not totp_code or not self.verify_user_totp(rec.user_id, totp_code):
                raise PermissionError("Valid 2FA TOTP code required")
        return rec

    def setup_totp(self, user_id: str) -> dict[str, str]:
        rec = self.users_by_id[user_id]
        secret = TwoFactorAuth.generate_secret()
        rec.totp_secret_enc = self.vault.encrypt(secret, aad=user_id)
        uri = f"otpauth://totp/AegisTrade:{rec.email}?secret={secret}&issuer=AegisTrade"
        return {"secret": secret, "provisioning_uri": uri}

    def enable_totp(self, user_id: str, code: str) -> bool:
        if not self.verify_user_totp(user_id, code):
            return False
        self.users_by_id[user_id].totp_enabled = True
        return True

    def verify_user_totp(self, user_id: str, code: str) -> bool:
        rec = self.users_by_id.get(user_id)
        if not rec or not rec.totp_secret_enc:
            return False
        secret = self.vault.decrypt(rec.totp_secret_enc, aad=user_id)
        return TwoFactorAuth.verify_code(secret, code)

    def create_access_token(self, user: UserRecord, ttl_minutes: int = 120) -> str:
        exp = int((datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)).timestamp())
        payload = {"sub": user.user_id, "email": user.email, "role": user.role, "exp": exp}
        b64 = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        sig = hmac.new(self._token_secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_access_token(self, token: str) -> dict | None:
        try:
            b64, sig = token.split(".", 1)
            expected = hmac.new(self._token_secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            payload = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
            if int(payload["exp"]) < int(datetime.now(timezone.utc).timestamp()):
                return None
            return payload
        except Exception:
            return None
