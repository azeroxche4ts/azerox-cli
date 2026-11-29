"""Encrypted credential vault, environment variable fallback, and secret redaction."""

from __future__ import annotations

import base64
import getpass
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from azerox.config.models import default_config_dir

CUSTOM_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "env_var": "GROQ_API_KEY",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "mistral": {
        "label": "Mistral AI",
        "base_url": "https://api.mistral.ai/v1",
        "default_model": "mistral-small-latest",
        "env_var": "MISTRAL_API_KEY",
    },
    "xai": {
        "label": "xAI (Grok)",
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-2-latest",
        "env_var": "XAI_API_KEY",
    },
    "together": {
        "label": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "env_var": "TOGETHER_API_KEY",
    },
    "perplexity": {
        "label": "Perplexity",
        "base_url": "https://api.perplexity.ai",
        "default_model": "sonar",
        "env_var": "PERPLEXITY_API_KEY",
    },
    "fireworks": {
        "label": "Fireworks AI",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "default_model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "env_var": "FIREWORKS_API_KEY",
    },
    "cerebras": {
        "label": "Cerebras",
        "base_url": "https://api.cerebras.ai/v1",
        "default_model": "llama-3.3-70b",
        "env_var": "CEREBRAS_API_KEY",
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "default_model": "meta/llama-3.1-70b-instruct",
        "env_var": "NVIDIA_API_KEY",
    },
    "freellmapi": {
        "label": "FreeLLMAPI",
        "base_url": "http://localhost:3001/v1",
        "default_model": "auto",
        "env_var": "FREELLMAPI_API_KEY",
    },
}

PROVIDER_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
    **{k: v["env_var"] for k, v in CUSTOM_PROVIDER_PRESETS.items()},
}

_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"sk-ant-[A-Za-z0-9\-_]{12,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9\-_]{12,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-_\.=]{16,}"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*['\"]?)[A-Za-z0-9\-_\.]{12,}"),
]


def mask_secret(secret: str | None) -> str:
    """Return a masked representation that never reveals the full secret."""
    if not secret:
        return "<unset>"
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known secret patterns and explicit secret strings from text."""
    if not text:
        return text
    cleaned = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, mask_secret(secret))
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


@dataclass
class CredentialRecord:
    """Stored metadata for a provider credential (secret kept encrypted)."""

    provider: str
    secret: str
    model: str | None = None
    last_tested_at: str | None = None
    last_test_ok: bool | None = None
    last_status_msg: str | None = None

    def to_public_dict(self) -> dict[str, str | bool | None]:
        return {
            "provider": self.provider,
            "masked_key": mask_secret(self.secret),
            "source": "vault",
            "model": self.model,
            "last_tested_at": self.last_tested_at,
            "last_test_ok": self.last_test_ok,
            "last_status_msg": self.last_status_msg,
        }


class SecretVault:
    """Encrypted local credential vault with 0600 permissions and env fallback."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or default_config_dir()
        self.vault_path = self.config_dir / "vault.enc"
        self.salt_path = self.config_dir / "vault.salt"

    def _ensure_dir(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.config_dir, 0o700)
        except OSError:
            pass

    def _get_or_create_salt(self) -> bytes:
        self._ensure_dir()
        if self.salt_path.is_file():
            return self.salt_path.read_bytes()
        salt = os.urandom(16)
        self.salt_path.write_bytes(salt)
        try:
            os.chmod(self.salt_path, 0o600)
        except OSError:
            pass
        return salt

    def _derive_fernet(self) -> Fernet:
        machine_id = ""
        for candidate in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
            if candidate.is_file():
                machine_id = candidate.read_text(encoding="utf-8", errors="ignore").strip()
                break
        material = f"{getpass.getuser()}::{machine_id}::{self.config_dir}".encode("utf-8")
        salt = self._get_or_create_salt()
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=200_000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(material))
        return Fernet(key)

    def _load_all(self) -> dict[str, CredentialRecord]:
        if not self.vault_path.is_file():
            return {}
        raw_enc = self.vault_path.read_bytes()
        if not raw_enc:
            return {}
        fernet = self._derive_fernet()
        try:
            decrypted = fernet.decrypt(raw_enc)
        except InvalidToken as exc:
            raise RuntimeError(
                "Unable to decrypt AZEROX credential vault. "
                "Verify file integrity or remove corrupted vault."
            ) from exc
        data = json.loads(decrypted.decode("utf-8"))
        records: dict[str, CredentialRecord] = {}
        for prov, item in data.items():
            records[prov] = CredentialRecord(
                provider=prov,
                secret=item["secret"],
                model=item.get("model"),
                last_tested_at=item.get("last_tested_at"),
                last_test_ok=item.get("last_test_ok"),
                last_status_msg=item.get("last_status_msg"),
            )
        return records

    def _save_all(self, records: dict[str, CredentialRecord]) -> None:
        self._ensure_dir()
        payload = {
            prov: {
                "secret": rec.secret,
                "model": rec.model,
                "last_tested_at": rec.last_tested_at,
                "last_test_ok": rec.last_test_ok,
                "last_status_msg": rec.last_status_msg,
            }
            for prov, rec in records.items()
        }
        fernet = self._derive_fernet()
        token = fernet.encrypt(json.dumps(payload).encode("utf-8"))
        tmp_path = self.vault_path.with_suffix(".enc.tmp")
        tmp_path.write_bytes(token)
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        tmp_path.replace(self.vault_path)

    def set_key(self, provider: str, secret: str, model: str | None = None) -> CredentialRecord:
        prov = provider.strip().lower()
        if not secret.strip():
            raise ValueError("API key cannot be empty")
        records = self._load_all()
        existing = records.get(prov)
        rec = CredentialRecord(
            provider=prov,
            secret=secret.strip(),
            model=model if model is not None else (existing.model if existing else None),
        )
        records[prov] = rec
        self._save_all(records)
        return rec

    def remove_key(self, provider: str) -> bool:
        prov = provider.strip().lower()
        records = self._load_all()
        if prov not in records:
            return False
        del records[prov]
        self._save_all(records)
        return True

    def get_key(self, provider: str) -> str | None:
        """Resolve credential from encrypted vault first, then environment variable."""
        prov = provider.strip().lower()
        records = self._load_all()
        if prov in records and records[prov].secret:
            return records[prov].secret
        env_name = PROVIDER_ENV_VARS.get(prov)
        if env_name:
            val = os.environ.get(env_name)
            if val and val.strip():
                return val.strip()
        return None

    def record_test_result(self, provider: str, ok: bool, message: str) -> None:
        prov = provider.strip().lower()
        records = self._load_all()
        if prov in records:
            rec = records[prov]
            rec.last_tested_at = datetime.now(timezone.utc).isoformat()
            rec.last_test_ok = ok
            rec.last_status_msg = redact_secrets(message, self.all_secrets())
            self._save_all(records)

    def list_keys(self) -> list[dict[str, str | bool | None]]:
        records = self._load_all()
        result: list[dict[str, str | bool | None]] = []
        seen: set[str] = set()
        for prov, rec in sorted(records.items()):
            seen.add(prov)
            result.append(rec.to_public_dict())
        for prov, env_name in sorted(PROVIDER_ENV_VARS.items()):
            if prov not in seen and os.environ.get(env_name):
                result.append(
                    {
                        "provider": prov,
                        "masked_key": mask_secret(os.environ.get(env_name)),
                        "source": f"env:{env_name}",
                        "model": None,
                        "last_tested_at": None,
                        "last_test_ok": None,
                        "last_status_msg": "Loaded from environment",
                    }
                )
        return result

    def all_secrets(self) -> list[str]:
        secrets: list[str] = []
        try:
            for rec in self._load_all().values():
                secrets.append(rec.secret)
        except RuntimeError:
            pass
        for env_name in PROVIDER_ENV_VARS.values():
            val = os.environ.get(env_name)
            if val:
                secrets.append(val)
        return secrets
