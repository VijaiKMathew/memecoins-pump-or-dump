"""Foreground holder for one tmux role window. Logs start and stop events, then waits."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qaggle.agents import load_agents
from qaggle.runlog import append_event


def _roles() -> dict[str, str]:
    try:
        _session, roles = load_agents()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return roles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True)
    args = parser.parse_args(argv)
    roles = _roles()
    if args.role not in roles:
        print(f"unknown role {args.role}")
        return 1
    brief = roles[args.role]
    append_event("agent_start", role=args.role, brief=brief)
    print(f"role {args.role}")
    print(brief)
    print("This window is the role log. Attach work here. Ctrl-C records a stop.")

    def _stop(_signum: int, _frame: object) -> None:
        append_event("agent_stop", role=args.role)
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        signal.pause()
    except AttributeError:
        import time

        while True:
            time.sleep(3600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
