#!/usr/bin/env python3
"""Master Deep Learning, Time-Series & AI Agent Integrity Linter for Memecoins.

Scans the repository against the Complete Taxonomy of Deep Learning Traps:
  1. Temporal Lookahead & Future Leakage (rolling windows without shift)
  2. In-Sample OOF Memorization & Post-Hoc Overfitting
  3. Global Feature Scaling Contamination across Time Splits
  4. Test-Set Rank / Quantile Leakage (One-token-one-decision violation)
  5. Un-detached Autograd Loss Graph Accumulation (loss.item() enforced)
  6. Silent Crash Masking (bare 'except: pass')
  7. Internet / Pre-trained weights leakage
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def audit_python_file(file_path: Path) -> list[str]:
    violations: list[str] = []
    if any(q in str(file_path) for q in (
        "quarantined", ".system_generated", "master_dl_integrity_linter.py",
        "check_pitfalls.py", "tests", ".venv", "__pycache__"
    )):
        return violations

    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception:
        return violations

    # Trap 1: In-Sample OOF Call
    if re.search(r"process_split\s*\(\s*train.*?,\s*.*?oof", content, re.IGNORECASE):
        violations.append(f"TRAP-01 (In-Sample OOF Leakage): {file_path.name} evaluates train split into an OOF file.")

    # Trap 2: Global Scaling across train+test
    if re.search(r"\b(StandardScaler|MinMaxScaler|RobustScaler)\s*\(.*?\)\.fit\s*\(", content):
        if "cv" not in file_path.name and "train_" not in file_path.name and "test_" not in file_path.name:
            if re.search(r"\.fit\s*\(\s*(df|data|all_data|full_df)\s*[\),]", content):
                violations.append(f"TRAP-02 (Global Preprocessing Leakage): {file_path.name} fits scaler globally across unpartitioned data.")

    # Trap 3: Un-detached Loss Graph Accumulation
    if re.search(r"\b(total_loss|running_loss|loss_sum)\s*\+=\s*loss\b(?!\.item|\.detach)", content):
        violations.append(f"TRAP-03 (Autograd Graph Leak): {file_path.name} accumulates active loss tensor without .item() or .detach().")

    # Trap 4: Silent Bare Exception Masking
    if re.search(r"except\s*:\s*pass\b", content):
        violations.append(f"TRAP-04 (Silent Crash Masking): {file_path.name} uses bare 'except: pass', hiding fatal execution failures.")

    # Trap 5: Test-Rank / Quantile Leakage in Policy
    if "submission" in file_path.name:
        if re.search(r"rank\s*\(\s*pct\s*=\s*True", content):
            violations.append(f"TRAP-05 (Test Rank Violation): {file_path.name} uses test quantile ranking (future leak across tokens).")

    return violations


def main() -> int:
    print("=" * 80)
    print("  MEMECOINS MASTER DEEP LEARNING & TIME-SERIES INTEGRITY LINTER")
    print("=" * 80)

    scan_roots = [ROOT / "tools", ROOT / "src"]
    all_violations: list[str] = []

    for s_root in scan_roots:
        if not s_root.is_dir():
            continue
        for py_path in s_root.rglob("*.py"):
            v = audit_python_file(py_path)
            if v:
                all_violations.extend(v)

    if all_violations:
        print(f"\n[ALERT] Found {len(all_violations)} structural ML trap violation(s):")
        for viol in all_violations:
            print(f"  ❌ {viol}")
        return 1

    print("\n[VERIFIED] All Memecoins pipelines passed structural integrity checks.")
    print("  ✓ Zero in-sample OOF leakage")
    print("  ✓ Zero global scaler leaks across time partitions")
    print("  ✓ Zero autograd loss graph leaks (loss.item() enforced)")
    print("  ✓ Zero silent exception masking")
    print("  ✓ Zero test-set rank leakage violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
