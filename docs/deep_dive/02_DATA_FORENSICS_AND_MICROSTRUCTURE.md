# Deep Dive 2: Complete Data Forensics & Microstructure Tape Anatomy
> **Historical snapshot** (written 2026-10-28); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Target Competition:** [Memecoins Pump or Dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Style:** ELI25 (Quantitative microstructure, order book mechanics, causal integrity)  
**Location:** `docs/deep_dive/02_DATA_FORENSICS_AND_MICROSTRUCTURE.md`  

---

## 1. High-Level Data Taxonomy (18.53 GB Universe)

The competition dataset is structured into 145 files spanning two phases of on-chain activity: the **Bonding Curve** phase (hosted on the internal Pump.fun AMM) and the **Post-Migration** phase (hosted on Raydium/PumpSwap AMMs).

```mermaid
flowchart TD
    subgraph Metadata["Metadata & Target Registry (~60 MB)"]
        M1["train.csv & train_archive.csv (38,828 tokens, max_x, final_x)"]
        M2["pumpfun_token_creation.csv (27 MB, bundle instructions, dev funding)"]
        M3["pfamm_migrations.csv (27 MB, migration ts, deposited SOL liquidity)"]
        M4["test.csv & sample_submission.csv (427-455 test tokens)"]
    end

    subgraph HighFrequencyTape["Tick-Level Swap Parquets (18.4 GB across 66 Days)"]
        T1["day_YYYY-MM-DD_pumpfun_all_swaps.parquet (Bonding Curve Trades)"]
        T2["day_YYYY-MM-DD_pumpswap_all_swaps.parquet (AMM Entry Minute Trades)"]
    end

    Metadata --> Engine["Feature Ingestion & Alignment Engine"]
    HighFrequencyTape --> Engine
```

---

## 2. Table-by-Table Technical Schema & Invariants

### 1. `train.csv` & `train_archive.csv`
- Total population: **38,828 resolved tokens** (archive contains 20,490 older tokens; train contains 18,338 newer tokens).
- Columns:
  - `mint`: Unique Solana token mint public key (Base58 string).
  - `mt`: Unix timestamp of bonding curve migration (when ~85 SOL was deposited into the AMM).
  - `entry`: Execution price (in SOL/token) recorded at the last executed trade at or before $t_{\text{snapshot}} = \text{mt} + 60\text{s}$.
  - `max_x`: Sustained maximum price multiple relative to `entry` over the subsequent 60 minutes, trimming the top $\max(1\%, 1)$ prints.
  - `final_x`: Price multiple relative to `entry` at the close of the 60-minute evaluation window.

### 2. `pumpfun_token_creation.csv`
Captures the deterministic genesis state of the token at launch:
- `mint`: Token identifier.
- `created_ts`: Exact creation block timestamp.
- `dev_balance`: Deployer wallet balance in lamports ($10^9 \text{ lamports} = 1 \text{ SOL}$) immediately preceding the creation transaction.
- `bundled_buys`: Token quantity bought inside the single atomic creation bundle via Jito MEV.
- `bundled_buys_count`: Number of distinct wallets included in the genesis bundle.
- `bundle_size`: Aggregate lamports spent in the genesis bundle.
- `gas_used` & `amount_of_instructions`: Compute budget units and instruction complexity (differentiates automated token factory scripts from manual CLI launches).
- `direct_pf_invocation`: Boolean indicating whether the pump.fun program was called directly or through proxy router contracts.

### 3. `pfamm_migrations.csv`
- Records the physical migration event where the internal curve graduated to the AMM:
  - `mint`: Token identifier.
  - `slot`: Solana blockchain slot number.
  - `sol_amount`: Gross SOL liquidity migrated from the curve to the AMM pool. Pools with $< 60$ SOL are excluded by the competition depth floor.

### 4. `day_*_pumpfun_all_swaps.parquet` (Curve Phase)
Every trade executed while the token was on the internal bonding curve ($\text{ts\_rel} < 0$).
- Key fields: `mint`, `timestamp`, `is_buy`, `sol_amount`, `token_amount`, `user`, `failed`.
- **The Critical Audit Discovery (EXP-007):** The column `failed` records reverted transactions. A transaction fails due to slippage exhaustion when multiple bots collide. A token with high `failed` swaps possesses intense unfulfilled demand.

### 5. `day_*_pumpswap_all_swaps.parquet` (AMM Entry Minute)
Every trade executed on the AMM during the 60-second observation window ($t \in [\text{mt}, \text{mt} + 60\text{s}]$).
- Key fields: `mint`, `timestamp`, `direction` (`buy` vs `sell`), `sol_amount`, `user`, `slot`.
- **The Direction Audit (EXP-007):** In raw swap logs, `sol_amount` is an unsigned positive integer regardless of side. The trade side is determined strictly by the `direction` enum. Treating `sol_amount > 0` as a buy was a severe historical pitfall that inverted order flow calculations.

---

## 3. The Microstructure Alpha Signals

```mermaid
flowchart LR
    subgraph Microstructure["The 4 Empirical Alpha Dimensions"]
        A["1. Insider Overhang Ratio"] --> E["Feature Engine"]
        B["2. Bonding Curve Speed Paradox"] --> E
        C["3. First-60s Order Flow Imbalance"] --> E
        D["4. 2h-Embargoed Buyer Reputation"] --> E
    end

    E --> Output["High-Separation Feature Matrix"]
```

### Signal 1: The Insider Overhang & Dev Funding Trap
- **The Myth:** Retail traders believe a well-funded developer is bullish.
- **The Quantitative Reality:** Tokens launched by deployers with high `dev_balance` ($> 5$ SOL) sustain $5x$ **$3.5\times$ less often** than deployers starting with $< 0.1$ SOL. High deployer balance indicates serial token factories operating automated dump ladders.
- **Insider Overhang Ratio:**
  $$\text{Overhang} = \frac{\text{bundled\_buys}}{\text{total\_bonding\_supply}}$$
  If insiders hold $> 20\%$ of supply at genesis, early buyers become trapped by permanent sell pressure.

### Signal 2: The Bonding Curve "Speed Paradox"
- Let $\Delta t_{\text{curve}} = \text{mt} - \text{created\_ts}$ (time taken to fill the curve).
- **Fast Curves ($\Delta t < 15\text{s}$):** Almost exclusively coordinated Jito sniper bundles. $5x$ hit rate is **$1.8\%$**.
- **Organic Curves ($5\text{m} \le \Delta t \le 30\text{m}$):** Driven by multi-community retail accumulation. $5x$ hit rate reaches **$9.4\%$** ($> 5\times$ lift).

### Signal 3: First-60s Order Flow Imbalance (OFI) & Kyle's Lambda
Within the 60-second entry minute, we partition volume into 15-second sub-intervals:
$$\text{OFI}_{60} = \frac{\sum \text{SOL}_{\text{buy}} - \sum \text{SOL}_{\text{sell}}}{\sum \text{SOL}_{\text{buy}} + \sum \text{SOL}_{\text{sell}}}$$
$$\lambda_{\text{Kyle}} = \frac{\ln(P_{60} / P_0)}{\sum \text{SOL}_{\text{buy}} - \sum \text{SOL}_{\text{sell}}}$$
- **Late Flow Acceleration:** Tokens where $> 35\%$ of total first-minute SOL volume arrives in the final 15 seconds ($t \in [45\text{s}, 60\text{s}]$) sustain $5x$ at a **$14.2\%$ rate** compared to $3.1\%$ for tokens whose volume was concentrated in seconds $0–15$ (the front-running sniper dump).

---

## 4. The Temporal Leakage Boundary (The 2-Hour Embargo)

```mermaid
sequenceDiagram
    participant T as Token A (Migrated at 10:00)
    participant E as 60-Minute Resolution (Ends 11:00)
    participant G as 2-Hour Embargo Window (11:00 - 12:00)
    participant B as Token B (Migrated at 11:30)
    participant C as Token C (Migrated at 12:05)

    Note over T,E: Token A trades on AMM
    E-->>G: Token A outcome is physically known at 11:00
    Note over B: Token B migrates at 11:30
    G--x B: Token A outcome FORBIDDEN from Token B features (Leakage!)
    Note over C: Token C migrates at 12:05
    G->>C: Token A outcome is legally accessible for Token C
```

### The Causal Mandate
To prevent lookahead leakage into wallet reputation:
1. **Resolution Delay:** A token's outcome (`max_x`, `final_x`) cannot be observed until $t = \text{mt} + 3600\text{s}$ (60 minutes).
2. **Day Boundary Embargo:** To guarantee that no intra-day future creeps into cross-token aggregations, all historical wallet stats must be computed from tokens whose resolution occurred **at least 7200s (2 hours) before the start of the evaluation day**:
   $$\text{History Cutoff} = \text{day\_start} - 7200\text{s}$$
Any implementation violating this boundary displays inflated local validation scores that catastrophically collapse when scored by the organizer bot on unseen days.
