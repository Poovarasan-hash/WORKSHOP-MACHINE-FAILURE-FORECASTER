"""Authentication and RBAC unit tests."""

from pathlib import Path

import pytest

from authentication.auth import (
    authenticate_user,
    hash_password,
    register_user,
    request_password_reset,
    verify_password,
)
from authentication.permissions import can_access_page
from database.db import init_db


def test_password_hashing_and_verification() -> None:
    hashed = hash_password("SecurePass123")
    assert hashed != "SecurePass123"
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("SecurePass123", hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_register_login_and_rbac(tmp_path: Path) -> None:
    db_file = tmp_path / "test_auth.db"
    init_db(db_file)

    admin = register_user("boss", "boss@workshop.local", "AdminPass!1", "Boss", role="admin", db_path=db_file)
    user = register_user("tech", "tech@workshop.local", "UserPass!1", "Tech", role="user", db_path=db_file)

    assert authenticate_user("boss", "AdminPass!1", db_path=db_file) is not None
    assert authenticate_user("tech@workshop.local", "UserPass!1", db_path=db_file) is not None
    assert authenticate_user("tech", "badpass", db_path=db_file) is None

    with pytest.raises(ValueError):
        register_user("tech", "other@workshop.local", "UserPass!2", db_path=db_file)

    assert can_access_page(admin, "Model Lab") is True
    assert can_access_page(user, "Model Lab") is False
    assert can_access_page(user, "Admin Panel") is False
    assert can_access_page(user, "Dashboard") is True

    ok, msg = request_password_reset("tech@workshop.local", db_path=db_file)
    assert ok is True
    assert "reset" in msg.lower()
