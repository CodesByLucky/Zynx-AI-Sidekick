"""Secrets in Windows Credential Manager via keyring.

Never read secrets from config.yaml, env files, or anything the model can see.
Tools and the model must never be given access to this module (no keyring tool, ever).

The credential service is "zynx". Before the rename it was "jarvis": an entry found only under the legacy
service is copied to "zynx", read back to prove it is identical, and only then deleted from the legacy
service (one log line, never the value).
"""
from __future__ import annotations

import logging

import keyring
import keyring.errors

SERVICE = "zynx"
LEGACY_SERVICE = "jarvis"   # pre-rename credential service: only ever READ, to migrate entries into SERVICE
KNOWN = ("groq", "telegram_token")
# Gmail (written only by scripts/setup_gmail.py, read only by gmail_client.py). Two separate OAuth grants:
# the read token can never send. Windows Credential Manager caps one entry at 2560 bytes: store fields, not JSON files.
GMAIL = ("gmail_client_id", "gmail_client_secret", "gmail_read_token", "gmail_send_token")

log = logging.getLogger("zynx.secrets")


class MissingSecret(RuntimeError):
    pass


def _migrate_legacy(name: str) -> str:
    """Move one entry from LEGACY_SERVICE to SERVICE. Returns its value, or "" if there is no legacy entry.

    The legacy entry is deleted only after the copy reads back identical. If anything fails the legacy
    entry stays where it is (and its value is still returned, so the app keeps working).
    """
    try:
        legacy = keyring.get_password(LEGACY_SERVICE, name)
    except Exception:
        return ""
    if not legacy:
        return ""
    try:
        keyring.set_password(SERVICE, name, legacy)
        if keyring.get_password(SERVICE, name) != legacy:
            log.warning("secret '%s' did not read back identical from the zynx credential service; kept the legacy entry", name)
            return legacy
    except Exception as e:
        log.warning("could not copy secret '%s' to the zynx credential service (%s); kept the legacy entry", name, type(e).__name__)
        return legacy
    try:
        keyring.delete_password(LEGACY_SERVICE, name)
    except Exception as e:
        log.warning("copied secret '%s' to the zynx credential service but could not delete the legacy entry (%s)", name, type(e).__name__)
        return legacy
    log.info("migrated secret '%s' to the zynx credential service", name)
    return legacy


def get_secret(name: str) -> str:
    value = keyring.get_password(SERVICE, name) or _migrate_legacy(name)
    if not value:  # keyring can silently return empty values on Windows
        raise MissingSecret(f"secret '{name}' is not set; run scripts/set_secrets.py")
    return value


def has_secret(name: str) -> bool:
    try:
        return bool(keyring.get_password(SERVICE, name) or _migrate_legacy(name))
    except Exception:
        return False


def set_secret(name: str, value: str) -> None:
    keyring.set_password(SERVICE, name, value)


def delete_secret(name: str) -> bool:
    """Remove one entry (e.g. a revoked Gmail token). True if something was deleted."""
    try:
        keyring.delete_password(SERVICE, name)
        return True
    except keyring.errors.PasswordDeleteError:
        return False
