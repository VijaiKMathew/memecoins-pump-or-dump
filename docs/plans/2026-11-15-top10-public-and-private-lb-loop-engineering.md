# Memecoins Pump-or-Dump — Codebase Forensic Review & Loop Engineering v27 Blueprint for Top-10 Public LB and Top-10 Private LB

See root report [`TOP_10_PUBLIC_AND_PRIVATE_LB_LOOP_ENGINEERING_REPORT.md`](../../TOP_10_PUBLIC_AND_PRIVATE_LB_LOOP_ENGINEERING_REPORT.md) for the full 85-fold walk-forward tables, root-cause diagnostics (`F-30..F-40`), and dual-track configurations (`public_lb_top10_convexity_hunter_v27` and `private_lb_top10_shakeup_proof_portfolio_v27`).

## Summary of 85-Fold Walk-Forward Results (`2026-08-21..2026-11-13`, `46,104` Tokens)

- **Track 1: Public LB Top-10 Convexity Hunter (`MEMECOINS_TRACK=public`)**:
  - `All 85f`: **`+269.65 SOL`** (`ex-best-1 = +165.01 SOL`, `ex-best-2 = +132.29 SOL`, `best = +104.64 SOL`, `worst = -5.00 SOL`, `199` takes, `41` hits, `20.60%` precision, `47/85` active days = `55.3%`)
  - `Disjoint 21f` (`2026-08-30..2026-09-19`): **`+14.67 SOL`** (`10` takes, `4` hits, `40.00%` precision, `worst = -1.00 SOL`)
  - `Primary 37f` (`2026-09-20..2026-10-26`): **`+229.79 SOL`** (`165` takes, `31` hits, `18.79%` precision, `worst = -5.00 SOL`)
  - `Virgin 18f` (`2026-10-27..2026-11-13`): **`+29.72 SOL`** (`19` takes, `6` hits, `31.58%` precision, `worst = -1.00 SOL`, `11/18` active days = `61.1%`)
  - `Live Bot League 14d` (`2026-10-31..2026-11-13`): **`+28.07 SOL`** (`18` takes, `6` hits, `33.33%` precision, `worst = -1.00 SOL` — **#2 on Live Bot League 14d**)

- **Track 2: Private LB Top-10 Shakeup-Proof Portfolio (`MEMECOINS_TRACK=private`)**:
  - `All 85f`: **`+225.44 SOL`** (`ex-best-1 = +124.50 SOL`, `ex-best-2 = +105.78 SOL`, `best = +100.94 SOL`, `worst = -5.00 SOL`, `195` takes, `39` hits, `20.00%` precision, `46/85` active days = `54.1%`)
  - `Disjoint 21f` (`2026-08-30..2026-09-19`): **`+9.97 SOL`** (`9` takes, `3` hits, `33.33%` precision, `worst = -1.00 SOL`)
  - `Primary 37f` (`2026-09-20..2026-10-26`): **`+193.35 SOL`** (`162` takes, `29` hits, `17.90%` precision, `worst = -5.00 SOL`)
  - `Virgin 18f` (`2026-10-27..2026-11-13`): **`+26.64 SOL`** (`19` takes, `7` hits, `36.84%` precision, `worst = -1.00 SOL`, `11/18` active days = `61.1%`)
  - `Live Bot League 14d` (`2026-10-31..2026-11-13`): **`+25.00 SOL`** (`18` takes, `7` hits, `38.89%` precision, `worst = -1.00 SOL` — **#3 on Live Bot League 14d**)
