"""Secure authentication service using PBKDF2-HMAC-SHA256 password hashing."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from pathlib import Path
from typing import Any

from config.settings import (
    INITIAL_ADMIN_EMAIL,
    INITIAL_ADMIN_PASSWORD,
    INITIAL_ADMIN_USERNAME,
)
from database.db import get_connection
from database.models import log_audit_event, utc_now_iso

_HASH_ITERATIONS = 200_000
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    """Hash a password with a random 16-byte salt using PBKDF2-HMAC-SHA256."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _HASH_ITERATIONS)
    return f"pbkdf2_sha256${_HASH_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored PBKDF2 hash."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except (ValueError, AttributeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def has_admin_account(db_path: Path | str | None = None) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT 1 FROM users WHERE role = 'admin' LIMIT 1").fetchone()
    return row is not None


def bootstrap_admin_from_env(db_path: Path | str | None = None) -> bool:
    """Create the initial admin account from environment variables if none exists.

    Never hardcodes a production password. Returns True if an admin was created.
    """
    if has_admin_account(db_path):
        return False
    if not INITIAL_ADMIN_PASSWORD:
        return False
    try:
        register_user(
            username=INITIAL_ADMIN_USERNAME,
            email=INITIAL_ADMIN_EMAIL,
            password=INITIAL_ADMIN_PASSWORD,
            full_name="Workshop Administrator",
            role="admin",
            db_path=db_path,
        )
        return True
    except ValueError:
        return False


def register_user(
    username: str,
    email: str,
    password: str,
    full_name: str = "",
    role: str = "user",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    username_clean = username.strip().lower()
    email_clean = email.strip().lower()
    if len(username_clean) < 3 or not re.match(r"^[a-z0-9_.-]+$", username_clean):
        raise ValueError("Username must be at least 3 characters (letters, numbers, _, ., -).")
    if not _EMAIL_RE.match(email_clean):
        raise ValueError("Please enter a valid email address.")
    if role not in ("admin", "user"):
        raise ValueError("Role must be 'admin' or 'user'.")

    pw_hash = hash_password(password)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (username_clean, email_clean),
        ).fetchone()
        if existing:
            raise ValueError("An account with that username or email already exists.")
        cur = conn.execute(
            """
            INSERT INTO users (username, email, full_name, password_hash, role, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (username_clean, email_clean, full_name.strip(), pw_hash, role, utc_now_iso()),
        )
        user_id = int(cur.lastrowid)

    log_audit_event(
        username=username_clean,
        role=role,
        action="user_registered",
        entity_type="user",
        entity_id=str(user_id),
        details=f"Registered {role} account '{username_clean}'",
        db_path=db_path,
    )
    return {
        "id": user_id,
        "username": username_clean,
        "email": email_clean,
        "full_name": full_name.strip(),
        "role": role,
        "is_active": 1,
    }


def authenticate_user(
    identifier: str,
    password: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Authenticate by username or email. Returns user dict (without hash) or None."""
    ident = identifier.strip().lower()
    if not ident or not password:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE (username = ? OR email = ?) LIMIT 1",
            (ident, ident),
        ).fetchone()
        if not row:
            return None
        if not row["is_active"]:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        conn.execute(
            "UPDATE users SET last_login = ? WHERE id = ?",
            (utc_now_iso(), row["id"]),
        )

    user = {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "full_name": row["full_name"] or row["username"],
        "role": row["role"],
        "is_active": bool(row["is_active"]),
    }
    log_audit_event(
        username=user["username"],
        role=user["role"],
        action="user_login",
        entity_type="user",
        entity_id=str(user["id"]),
        details="Successful sign-in",
        db_path=db_path,
    )
    return user


def list_users(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, username, email, full_name, role, is_active, created_at, last_login FROM users ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def set_user_active(
    user_id: int,
    is_active: bool,
    actor_username: str,
    db_path: Path | str | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (int(is_active), int(user_id)))
    log_audit_event(
        username=actor_username,
        role="admin",
        action="user_status_changed",
        entity_type="user",
        entity_id=str(user_id),
        details=f"Set active={is_active}",
        db_path=db_path,
    )


def update_user_role(
    user_id: int,
    new_role: str,
    actor_username: str,
    db_path: Path | str | None = None,
) -> None:
    if new_role not in ("admin", "user"):
        raise ValueError("Invalid role.")
    with get_connection(db_path) as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, int(user_id)))
    log_audit_event(
        username=actor_username,
        role="admin",
        action="user_role_changed",
        entity_type="user",
        entity_id=str(user_id),
        details=f"Changed role to {new_role}",
        db_path=db_path,
    )


def request_password_reset(email: str, db_path: Path | str | None = None) -> tuple[bool, str]:
    """Safe password-reset interface suitable for local/cloud demo without SMTP."""
    email_clean = email.strip().lower()
    if not _EMAIL_RE.match(email_clean):
        return False, "Please provide a valid email address."
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT username, role FROM users WHERE email = ?", (email_clean,)).fetchone()
    if row:
        log_audit_event(
            username=row["username"],
            role=row["role"],
            action="password_reset_requested",
            entity_type="user",
            entity_id=row["username"],
            details="Password reset requested via UI (offline mode: admin must reset password)",
            db_path=db_path,
        )
    # Generic message to avoid account enumeration
    return (
        True,
        "If an account matches that email, a reset request has been logged. "
        "In local/offline deployment mode, ask your workshop administrator to set a temporary password.",
    )


def admin_reset_password(
    user_id: int,
    new_password: str,
    actor_username: str,
    db_path: Path | str | None = None,
) -> None:
    pw_hash = hash_password(new_password)
    with get_connection(db_path) as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (pw_hash, int(user_id)))
    log_audit_event(
        username=actor_username,
        role="admin",
        action="admin_password_reset",
        entity_type="user",
        entity_id=str(user_id),
        details="Administrator reset user password",
        db_path=db_path,
    )
