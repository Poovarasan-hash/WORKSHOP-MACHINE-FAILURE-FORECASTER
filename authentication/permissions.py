"""Role-based access control (RBAC) helpers."""

from __future__ import annotations

from typing import Any

ADMIN_ONLY_PAGES: set[str] = {
    "Model Lab",
    "Inspection Scheduler",
    "Audit & Replay",
    "Admin Panel",
}

USER_ALLOWED_PAGES: list[str] = [
    "Dashboard",
    "Dataset Upload",
    "EDA & Insights",
    "Failure Prediction",
    "Alerts Center",
    "Maintenance History",
    "Reports",
]

ADMIN_ALL_PAGES: list[str] = [
    "Dashboard",
    "Dataset Upload",
    "EDA & Insights",
    "Model Lab",
    "Failure Prediction",
    "Alerts Center",
    "Inspection Scheduler",
    "Maintenance History",
    "Audit & Replay",
    "Reports",
    "Admin Panel",
]


def is_admin(user: dict[str, Any] | None) -> bool:
    return bool(user and user.get("role") == "admin")


def get_allowed_pages(user: dict[str, Any] | None) -> list[str]:
    if not user:
        return []
    return list(ADMIN_ALL_PAGES) if is_admin(user) else list(USER_ALLOWED_PAGES)


def can_access_page(user: dict[str, Any] | None, page_name: str) -> bool:
    if not user:
        return False
    if page_name in ADMIN_ONLY_PAGES:
        return is_admin(user)
    return page_name in USER_ALLOWED_PAGES
