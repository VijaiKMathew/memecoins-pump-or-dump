# Agent Operating Architecture: Memecoins Pump or Dump

**Domain:** `memecoins-pump-or-dump (Quantitative trading simulation)`  
**Primary Metric:** Sum of simulated PnL across 14 unseen daily test windows  
**Performance Target:** Super-Goldilocks take-profit (+240 to +300 SOL ceiling)  

---

## ⚡ Tier 1: In-File Execution Steps (Ordered Sequence)

1. **Environment Setup & Synchronization**:
   ```bash
   uv sync
   ```
   *Completion Criterion*: Environment resolves with zero dependency conflicts.

2. **Validation & Local Benchmarking**:
   ```bash
   uv run python tools/eval/baseline.py
   ```
   *Completion Criterion*: Benchmark executes with clean pass signals and reproducible metrics logged.

3. **Pre-Commit Quality Gate**:
   - Verify zero secrets in staged diffs.
   - Verify zero untracked data files > 25MB before commit.
   - Run local linting / formatting checks:
     ```bash
     .git/hooks/pre-commit
     ```
   *Completion Criterion*: Pre-commit hook exits with code 0.

4. **Submission Bundle Verification (When Applicable)**:
   ```bash
   uv run python tools/eval/metric.py --selftest
   ```
   *Completion Criterion*: Bundle verified against competition schema with zero warnings.

---

## 🛡️ Tier 2: In-File Reference & Hard Invariants

* **Safety Guardrails**: Dangerous git operations (`git push`, `git reset --hard`, `git clean -f`, `git branch -D`, `git checkout .`) are intercepted by `.claude/hooks/block-dangerous-git.sh`. Use standard branch workflows and pull requests.
* **Execution gate**:  Continuous ballistic take-profit (tp=32..38) with sqrt inventory sizing
* **Liquidity boundary**:  Hard-stop loss protection enforced against post-migration AMM cliffs
* **Simulation ceiling**:  4 CPU cores, 31GB RAM, max 1h per daily test window
* **Strict out-of-fold tape replay**:  No lookahead across 30d train / 1d test boundaries

---

## 📌 Tier 3: Disclosed Context Pointers

* **Architecture Decision Records**: Consult [`docs/adr/`](docs/adr/) for accepted architectural decisions and rationale.
* **Competition Configurations**: Consult [`configs/`](configs/) for authoritative schema definitions, hyperparameters, and budget ceilings.
* **Credentials & Secrets**: Consult [`CREDENTIALS_AUDIT.md`](CREDENTIALS_AUDIT.md) for environment variable contracts. Never hardcode keys.
* **Git Guardrails**: Intercept rules located in [`.claude/hooks/block-dangerous-git.sh`](.claude/hooks/block-dangerous-git.sh).
