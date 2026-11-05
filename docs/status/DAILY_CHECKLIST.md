# Daily Autonomous Inspection & Synchronization Checklist

**Purpose:** Comprehensive daily protocol to inspect, verify, and synchronize all competition artifacts, models, leaderboards, and bot sandboxes.  
**Frequency:** Execute at least once per daily rotation (recommended after 00:00 UTC / ~05:30 IST).  

---

## 1. Daily Rotation Protocol

### 1.1 Competition Data Synchronization
1. Run `uv run kaggle competitions files -c memecoins-pump-or-dump` to check for rotated test day parquets.
2. Re-download rotating competition files into `data/competition/`:
   - `test.csv`
   - `sample_submission.csv`
   - `train.csv`
   - `ranking_history.csv`
   - `pumpfun_token_creation.csv`
   - `pfamm_migrations.csv`
3. Download the new day's swap parquets on demand:
   - `day_<YYYY-MM-DD>_pumpfun_all_swaps.parquet`
   - `day_<YYYY-MM-DD>_pumpswap_all_swaps.parquet`
4. Touch `sample_submission.csv` and `test.csv` to ensure timestamp precedence over parquets.

### 1.2 Policy Execution & Safety Validation
1. Execute policy on fresh day: `uv run python notebooks/kernels/reputation_policy.py`.
2. Verify row count of `submission.csv` exactly matches `sample_submission.csv`.
3. Validate schema and bounds: `uv run python tools/checks/check_submission.py --file submission.csv`.
4. Run anti-leakage audit: `uv run python tools/checks/check_pitfalls.py --file submission.csv`.
5. Run one-token-one-decision audit: `uv run python tools/checks/check_batch_invariance.py` to confirm 100% per-token quarter-cut invariance (F-08).

### 1.3 Kaggle Kernel & Sandbox Submission
1. Push updated notebook to Kaggle: `uv run kaggle kernels push -p notebooks/published`.
2. Check kernel status: `uv run kaggle kernels status vijaikm/memecoins-early-buyer-reputation-policy`.
3. Submit generated `submission.csv` via `kaggle competitions submit`.
4. Verify public score via `uv run kaggle competitions submissions -c memecoins-pump-or-dump`.

### 1.4 Official Bot League Synchronization (`@pumpfun_competition_bot`)
1. Query `/status` and `/chart` on Telegram.
2. If a new version was uploaded or needs activation, send `/use <version>` (e.g. `/use v7`).
3. Record trial run result, last rotation result, and ranked version in `CHAMPION.json` and `docs/status/SUBMISSIONS.md`.

### 1.5 Codebase & Documentation Ledger Sync
1. Update `CHAMPION.json` with latest CV/LB and bot status.
2. Update `docs/status/CURRENT_STATE.md` with new rotation revision.
3. Update `docs/status/SUBMISSIONS.md` (append-only ledger).
4. Update `docs/status/TRACKER.md` with official standings.
5. Commit all changes cleanly with standard semantic commit messages (`docs(status): ...` / `feat(champion): ...`).
