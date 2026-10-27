"""Daily automation: fetch newest missing day tape(s), then log status.

Run daily (e.g. cron / launchd / manual):
  uv run python tools/ops/daily_automation.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from qaggle.repo import repo_root

LOG = repo_root() / "logs" / "daily_automation.log"


def log(msg: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("daily automation start")
    t0 = time.time()
    rc = subprocess.run(
        [sys.executable, "tools/datasets/day_tapes.py", "--newest-missing"],
        cwd=str(repo_root()),
    ).returncode
    log(f"day_tapes rc={rc} elapsed={time.time()-t0:.0f}s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
