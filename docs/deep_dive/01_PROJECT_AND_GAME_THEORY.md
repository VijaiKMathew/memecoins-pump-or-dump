# Deep Dive 1: Project Master Architecture & The Mathematical Game
> **Historical snapshot** (written 2026-10-28); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Target Competition:** [Memecoins Pump or Dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Style:** ELI25 (Clear, quantitative, mathematically rigorous, no hand-waving)  
**Location:** `docs/deep_dive/01_PROJECT_AND_GAME_THEORY.md`  

---

## 1. Executive Summary & Problem Formulation

In modern decentralized finance (specifically Solana's **Pump.fun** ecosystem), retail and algorithmic traders launch thousands of micro-cap tokens daily. The life cycle of every token follows a strict deterministic state transition:

```mermaid
stateDiagram-v2
    [*] --> BondingCurve: Token Created (Pump.fun)
    BondingCurve --> Migration: Curve Fills (~85 SOL / $12,000)
    Migration --> AMMTrading: Pool Seeded (Raydium / PumpSwap)
    AMMTrading --> HourEvaluation: Snapshot Taken at Migration + 60s
    HourEvaluation --> HitSustainedTP: Sustained max_x >= tp (Payoff: tp - 1.30)
    HourEvaluation --> MissHeldToOneHour: Sustained max_x < tp (Payoff: max(final_x - 1.30, -1.00))
    HitSustainedTP --> [*]
    MissHeldToOneHour --> [*]
```

### The Strategic Decision
For every token $i$ that completes bonding-curve migration, we are presented with all on-chain trading and event telemetry up to **60 seconds post-migration** ($t_{\text{entry}} = \text{mt}_i + 60\text{s}$).

At this precise instant, we must output a single decision scalar $tp_i \in \{0\} \cup [3, 100]$:
1. **$tp_i = 0$ (Abstain / Skip):** Payoff is exactly $0$. We take no risk and invest no simulated capital.
2. **$tp_i \in [3, 100]$ (Underwrite Long Position):** We commit 1 unit of capital at price $P_{\text{entry}}$ with a limit take-profit order at multiple $tp_i$.

---

## 2. Quantitative Payoff Mechanics & Asymmetry

The competition evaluation engine tracks the token's price over the subsequent 60 minutes ($t \in [60\text{s}, 3660\text{s}]$):

$$\text{Payoff}(tp_i) = \begin{cases} 
0, & \text{if } tp_i = 0 \\
tp_i - 1 - 0.30 = tp_i - 1.30, & \text{if } tp_i \ge 3 \text{ and sustained } \max_x \ge tp_i \\
\max(\text{final}_x - 1 - 0.30, -1.00), & \text{if } tp_i \ge 3 \text{ and sustained } \max_x < tp_i
\end{cases}$$

Where:
- $\mathbf{0.30}$ represents execution costs, slippage, and Raydium/PumpSwap swap fees (a $30\%$ friction round-trip penalty).
- $\mathbf{-1.00}$ represents the downside loss floor: you cannot lose more than your 1-unit stake.
- $\mathbf{\text{sustained } \max_x}$: To prevent flash-loan wicks, sandwich attacks, and artificial price painting from triggering target levels, the scorer **discards the top $\max(1\%, 1)$ highest trade prints** during the hour. The target $tp_i$ must be cleared by real, sustained market volume.
- $\mathbf{\text{final}_x}$: The closing multiple at the end of the 60-minute window relative to entry.

```mermaid
flowchart LR
    Decision{"Decision tp"}
    Decision -->|tp = 0| Skip["PnL = 0.00 (Zero Risk)"]
    Decision -->|tp >= 3| Monitor["Monitor 60 Minutes (Trim top 1%)"]
    Monitor -->|sustained max_x >= tp| Hit["PnL = tp - 1.30"]
    Monitor -->|sustained max_x < tp| Miss["PnL = max(final_x - 1.30, -1.00)"]
    
    style Skip fill:#2d3748,stroke:#cbd5e0,color:#fff
    style Hit fill:#22543d,stroke:#38a169,color:#fff
    style Miss fill:#742a2a,stroke:#e53e3e,color:#fff
```

---

## 3. The Break-Even Surface & The "Exclusion Dominance" Law

Let $p$ denote the true conditional probability that a token sustains $\max_x \ge tp$.  
Let $L_{\text{miss}} = \mathbb{E}[\max(\text{final}_x - 1.30, -1.00) \mid \text{miss}]$.

The Expected Value $\mathbb{E}[\text{PnL}]$ of taking a position at target $tp$ is:
$$\mathbb{E}[\text{PnL} \mid tp] = p \cdot (tp - 1.30) + (1 - p) \cdot L_{\text{miss}}$$

To achieve positive expected value ($\mathbb{E}[\text{PnL}] > 0$), the required precision $p^*$ is:
$$p^* = \frac{|L_{\text{miss}}|}{(tp - 1.30) + |L_{\text{miss}}|}$$

### Empirical Reality Table Across 38,828 Historical Tokens:

| Target ($tp$) | Win Payoff ($tp - 1.30$) | Typical Miss ($L_{\text{miss}}$) | Break-Even Precision ($p^*$) | Population Base Rate | Required Lift Over Base Rate |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **3** | $+1.70$ | $-0.85$ | **$33.3\%$** | $12.4\%$ | $2.7\times$ |
| **5** | $+3.70$ | $-0.85$ (or $-1.00$ cold) | **$18.7\%$** (cold: $21.3\%$) | $5.1\%$ | $3.7\times$ (cold: $4.2\times$) |
| **7** | $+5.70$ | $-0.88$ (or $-1.00$ cold) | **$13.4\%$** (cold: $14.9\%$) | $2.8\%$ | $4.8\times$ (cold: $5.3\times$) |
| **10** | $+8.70$ | $-0.92$ (or $-1.00$ cold) | **$9.6\%$** (cold: $10.3\%$) | $1.4\%$ | $6.9\times$ (cold: $7.4\times$) |
| **50** | $+48.70$ | $-1.00$ | **$2.0\%$** | $0.08\%$ | $25.0\times$ *(Mathematical Trap)* |

```mermaid
xychart-beta
    title "Break-Even Hit Rate vs Population Base Rate"
    x-axis ["tp=3", "tp=5", "tp=7", "tp=10", "tp=50"]
    y-axis "Probability (%)" 0 --> 40
    bar [12.4, 5.1, 2.8, 1.4, 0.08]
    line [33.3, 18.7, 13.4, 9.6, 2.0]
```

### The Core Prop-Desk Insight: Exclusion Dominates Selection
1. **Unconditional Trading is Suicide:** If you buy every token at $tp=5$, you lose $-21,025$ PnL across 66 days because the population base rate ($5.1\%$) is far below the break-even line ($18.7\%$).
2. **The Loss Floor Punishes Volume:** Taking 50 trades/day with $10\%$ precision results in $5$ hits ($+18.5$) and $45$ misses ($-38.25$), generating a net daily loss of **$-19.75$ PnL/day**. This is exactly why over 55 teams on the leaderboard have deeply negative scores.
3. **The Winning Strategy:** Medaling in this competition is a **high-conviction filtering problem**. We must skip $98\%$ of tokens at zero cost, taking only $4$ to $10$ positions per day where Bayesian-shrunk signals push precision above $25\%$.

---

## 4. Leaderboard Structure: Sandbox vs The 14-Day Scoring Bot

```mermaid
flowchart TD
    subgraph Sandbox["Kaggle Public Leaderboard (Sandbox Only)"]
        K1["1 Day / 455 Tokens (2026-10-05)"] --> K2["Scores Once; High Noise Variance"]
        K2 --> K3["Used for Handshake & Image Verification"]
    end

    subgraph Bot["Official Final Evaluation (Prize Decider)"]
        B1["Notebook Freeze (2026-11-30)"] --> B2["Telegram Bot Runs Published Notebook"]
        B2 --> B3["Evaluates 14 Unseen Post-Freeze Days (2026-12-01..12-14)"]
        B3 --> B4["Final Score = SUM of 14 Daily PnLs"]
    end
    
    style Sandbox fill:#4a5568,stroke:#a0aec0,color:#fff
    style Bot fill:#2b6cb0,stroke:#63b3ed,color:#fff
```

### Binding Competition Rules (From Rules Page):
1. **Train Inside the Run:** No external pretrained weights, no pickles, no literal hardcoded arrays. Models must train from scratch inside the Kaggle notebook from attached data.
2. **Zero Internet & Zero On-Chain API Calls:** Internet disabled. No RPC queries to Solana nodes, Birdeye, DexScreener, or Solscan.
3. **One Token, One Decision:** A token's decision cannot depend on subsequent tokens or whole-day test distributions. Batch-invariance must be preserved: scoring a token individually must yield the identical $tp$ as scoring it within a batch of 455.
4. **Execution Budget:** Must execute entirely on 4-core Kaggle CPU within ~1 hour.
