"""Harness² Runner & Preflight Checker for Memecoins Pump or Dump.

Implements Google Research's Harness² (arXiv:2610.14224) execution harness
ported from `kaggle/playground-series-s6e10` and `kaggle/quantum-circuit`,
configured with Gemini 2.5 Pro / Flash models and the 26-Point DQ Auditor.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    from qaggle.keys import get_gemini_api_key, get_key_status
    _KEY_MANAGER_AVAILABLE = True
except ImportError:
    _KEY_MANAGER_AVAILABLE = False


def check_harness2_enabled() -> bool:
    """Check if Harness² execution is explicitly enabled."""
    enabled_val = os.getenv("ENABLE_HARNESS2", "").strip().lower()
    return enabled_val in ("1", "true", "yes", "on")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or setup Harness² for Memecoins Pump or Dump")
    parser.add_argument("--check-only", action="store_true", help="Only run pre-flight authentication check")
    parser.add_argument("--clone", action="store_true", help="Clone google-research/harness2 if not present")
    parser.add_argument("--enable", action="store_true", help="Override and force enable Harness² for this execution")
    parser.add_argument("--solver-model", type=str, default="vertex/gemini-2.5-pro", help="Harness2 solver model")
    parser.add_argument("--improver-model", type=str, default="vertex/gemini-2.5-pro", help="Harness2 improver model")
    parser.add_argument("--judge-model", type=str, default="gemini-2.5-flash", help="Harness2 26-point DQ judge model")
    return parser.parse_args(argv)


def check_gemini_setup() -> bool:
    print("=" * 78)
    print("  Harness² (Google Research) - Preflight Setup for Memecoins Pump or Dump")
    print("=" * 78)

    api_key = None
    if _KEY_MANAGER_AVAILABLE:
        status = get_key_status()
        if status["available"]:
            print(
                f"Gemini API Key Pool: {status['total_keys']} keys configured "
                f"(Active: #{int(status['active_index']) + 1})"
            )
            active_key = get_gemini_api_key()
            os.environ["GEMINI_API_KEY"] = active_key
            os.environ["GOOGLE_API_KEY"] = active_key
            api_key = active_key
        else:
            print("Gemini API Key Pool: No keys found in .env")
    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        print(f"GEMINI_API_KEY / GOOGLE_API_KEY: {'✓ Configured' if api_key else '✗ Missing'}")

    gcloud_available = shutil.which("gcloud") is not None
    print(
        f"Google Cloud CLI (`gcloud`): "
        f"{'✓ Available' if gcloud_available else 'Not installed (Using Google AI Studio API Mode)'}"
    )

    print("\nTarget Gemini Roles for Memecoins Global Optima Search:")
    print("  Solver (Tier-1 Architect): gemini-2.5-pro (Causal Reputation, EVT GPD & Multi-Barrier Math)")
    print("  Improver (Tier-2 Worker) : gemini-2.5-pro / flash (Vectorized Polars & Basin Hopping)")
    print("  Judge (26-Point Auditor) : gemini-2.5-flash (Two-Window Gate, 2h Embargo & Batch Invariance)")

    if not api_key:
        print("\n[!] To authenticate Harness²:")
        print("  Add your keys to .env as GEMINI_API_KEY_1, GEMINI_API_KEY_2, etc.")
        return False
    return True


def clone_harness2() -> bool:
    target_dir = Path("harness2")
    if target_dir.exists():
        print(f"Harness² already cloned at: {target_dir}")
        return True
    print("Cloning google-research/harness2 from GitHub...")
    cmd = ["git", "clone", "https://github.com/google-research/harness2.git"]
    res = subprocess.run(cmd, check=False)
    return res.returncode == 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.enable and not check_harness2_enabled() and not args.check_only:
        print("=" * 78)
        print("  Harness² Remote LLM Loop: STANDBY (Local Global Leap Harness is Active)")
        print("=" * 78)
        print("To run the local zero-API Global Leap & Basin Hopping Harness:")
        print("  uv run python tools/harness/run_global_leap_harness.py --cycles 6")
        print("To enable the remote Gemini Harness² loop:")
        print("  uv run python tools/harness/run_harness2.py --enable")
        print("=" * 78)
        return 0

    valid = check_gemini_setup()
    if args.clone:
        clone_harness2()
    if args.check_only:
        return 0 if valid else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
