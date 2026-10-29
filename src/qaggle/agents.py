"""Role names and commands for the four-role multi-agent session (`configs/agents.json`)."""

from __future__ import annotations

import sys

from qaggle.repo import read_json, repo_root


def load_agents() -> tuple[str, dict[str, str]]:
    """Return `(session_name, roles_dict)` from `configs/agents.json`."""
    payload = read_json(repo_root() / "configs" / "agents.json")
    session = str(payload.get("session") or "")
    roles = payload.get("roles")
    if not session.isidentifier():
        raise ValueError("session name must be an identifier")
    if not isinstance(roles, dict) or not roles:
        raise ValueError("roles object is empty")
    cleaned = {str(name): str(brief) for name, brief in roles.items()}
    if any(not name.isidentifier() for name in cleaned):
        raise ValueError("role names must be identifiers")
    return session, cleaned


def role_command(role: str) -> list[str]:
    """Build argv list to launch `tools/agents/role_session.py` for `role`."""
    _session, roles = load_agents()
    if role not in roles:
        raise ValueError(f"unknown role {role}")
    return [
        sys.executable,
        str(repo_root() / "tools" / "agents" / "role_session.py"),
        "--role",
        role,
    ]
