"""Start, inspect, and stop the four-role tmux session (`scout`, `engineer`, `falsifier`, `assembler`).

Windows are created with a fixed argv. Role names come from `configs/agents.json`.
No shell string is interpolated.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qaggle.agents import load_agents, role_command
from qaggle.repo import repo_root
from qaggle.runlog import append_event


def _config() -> tuple[str, list[str]]:
    try:
        session, roles = load_agents()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return session, list(roles)


def _tmux() -> str:
    binary = shutil.which("tmux")
    if binary is None:
        raise SystemExit("tmux is not on PATH")
    return binary


def _run(argv: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=check, capture_output=True, text=True)


def _role_argv(role: str) -> list[str]:
    try:
        return role_command(role)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def start() -> int:
    binary = _tmux()
    session, roles = _config()
    probe = subprocess.run([binary, "has-session", "-t", session], check=False, capture_output=True)
    if probe.returncode == 0:
        print(f"session {session} already exists")
        return 0
    root = str(repo_root())
    first, *rest = roles
    _run([binary, "new-session", "-d", "-s", session, "-n", first, "-c", root, *_role_argv(first)])
    for role in rest:
        _run([binary, "new-window", "-t", session, "-n", role, "-c", root, *_role_argv(role)])
    append_event("tmux_start", session=session, roles=",".join(roles))
    print(f"started {session} with {', '.join(roles)}")
    print(f"attach with: tmux attach -t {session}")
    return 0


def status() -> int:
    binary = _tmux()
    session, _roles = _config()
    result = subprocess.run(
        [binary, "list-windows", "-t", session, "-F", "#{window_index} #{window_name}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"session {session} is not running")
        return 1
    print(result.stdout.strip())
    return 0


def stop() -> int:
    binary = _tmux()
    session, _roles = _config()
    result = subprocess.run([binary, "kill-session", "-t", session], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"session {session} is not running")
        return 1
    append_event("tmux_stop", session=session)
    print(f"stopped {session}")
    return 0


def note(role: str, text: str) -> int:
    _session, roles = _config()
    if role not in roles:
        print(f"unknown role {role}")
        return 1
    append_event("agent_note", role=role, text=text)
    print(f"noted {role}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop", "note"))
    parser.add_argument("--role", default="")
    parser.add_argument("--text", default="")
    args = parser.parse_args(argv)
    if args.action == "start":
        return start()
    if args.action == "status":
        return status()
    if args.action == "stop":
        return stop()
    if not args.role or not args.text:
        print("note requires --role and --text")
        return 1
    return note(args.role, args.text)


if __name__ == "__main__":
    raise SystemExit(main())
