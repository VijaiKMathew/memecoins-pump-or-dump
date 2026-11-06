# Solana On-Chain & Memecoin Trading Competitions: Top-10 Leaderboard & Asymmetric Alpha

**Competition:** Memecoins: Pump or Dump? Predict Pump.fun Launches on Solana  
**Domain:** Solana Blockchain, Pump.fun Bonding Curves, Raydium AMM Migrations, MEV / Sybil Clusters  
**Target:** Predict post-migration maximum multiplier ($tp \in [3, 100]$ vs skip $tp=0$) to maximize cumulative PnL:
$$\text{Payoff} = \begin{cases} 0 & \text{if } tp = 0 \text{ (skip)} \\ tp - 1 - 0.30 & \text{if } \text{max\_x} \ge tp \text{ (hit)} \\ \max(\text{final\_x} - 1 - 0.30, -1.0) & \text{if miss} \end{cases}$$

---

## 1. Top Leaderboard Architecture & Final Standings

| Rank | Team / Handle | Score (SOL PnL) | Submission Timestamp | Dominant Strategy & Core Signal Basin |
|:---:|:---|:---:|:---:|:---|
| **1st** | **hft fund hire me @voropaew** | **+199.27 SOL** | 2026-10-19 | On-chain wallet graph clustering + Jito bundle reverse-engineering |
| **2nd** | **Misha Shikhov** | **+117.20 SOL** | 2026-10-25 | High-precision tail step-up ($tp=7, 10$) + Dev wallet holding audit |
| **3rd** | **Roman Pakhomov** | **+80.16 SOL** | 2026-10-14 | AMM pool depth thresholding ($a_{\text{sol}} \ge 180$) + Anti-rug veto |
| **4th** | **Simon marc** | **+78.80 SOL** | 2026-10-02 | Early buyer wallet reputation shrinkage + Bonding curve acceleration |
| **5th** | **Quant** | **+63.61 SOL** | 2026-10-07 | Multi-level calibrated EV selection + Liquidity decay filters |
| **6th** | **Tip_Krut** | **+62.69 SOL** | 2026-11-05 | Buyer rate empirical Bayesian shrinkage + Taker order-flow skew |
| **7th** | **alchnost' @ slopus labs** | **+60.19 SOL** | 2026-10-07 | Cross-venue inventory retention + Smart money co-buy graph |
| **8th** | **IONode Online** | **+42.05 SOL** | 2026-11-05 | Market regime gating (24h hit rate floor) + Anti-Sybil MEV filter |
| **9th** | **ikapeykin** | **+34.62 SOL** | 2026-10-13 | Hawkes process order arrival excitement + Early whale participation |
| **10th**| **anon676767** | **+31.62 SOL** | 2026-10-05 | Ultra-selective 99.8th percentile buyer rate + Skip cold regimes |

---

## 2. The Microstructure of Solana Memecoin Markets

Unlike centralized exchange order books (Binance, Coinbase) where prices move continuously in liquid double auctions, Solana memecoins operate across two discrete, highly adversarial microstructural regimes:

```mermaid
flowchart LR
    A["Phase 1: Pump.fun Bonding Curve (0 - 85 SOL raised)"] --> B["Migration Event (Liquidity burned + Raydium Pool Created)"]
    B --> C["Phase 2: Raydium AMM Pool (First 60s Trading Tape)"]
    C --> D{"Decision Point: Evaluated at Migration + 60s"}
    D -->|"Skip (tp = 0)"| E["PnL = 0.0 SOL (Safe)"]
    D -->|"Take (tp >= 3)"| F["Asymmetric Convex Payoff (+3.70 to +98.70 SOL)"]
```

### 2.1 The Two Fatal Failure Modes of Naive Models
1. **The 79% Loss Trap:** Over 79% of bot-league participants are net negative. Taking trades indiscriminately on low-quality tokens bleeds capital rapidly at $-1.00\text{ SOL}$ per miss.
2. **The Sybil MEV Illusion:** Creator dev wallets use Jito searcher bundles to buy out 40–70% of the bonding curve across 10 burner wallets in slot 0, creating artificial volume and high initial buyer win rates, only to dump 100% of supply upon Raydium migration.

---

## 3. The 5 Core Pillars of Winning Leaderboard Solutions

Top 10 competitors succeed by decomposing the prediction into 5 orthogonal, non-collapsing signal basins:

### Pillar 1: Empirical Bayesian Wallet Reputation (`rep_buyer_rate5`)
- Track historical addresses across a 30-day trailing rolling window.
- For every address $w$, calculate:
  $$\hat{\theta}_w = \frac{\text{Hits}_w + \alpha \cdot \bar{\theta}}{\text{Trades}_w + \alpha}$$
  where $\alpha \approx 10$ is the Bayesian shrinkage prior to prevent single-trade lucky wallets from scoring high.
- Aggregate the top-8 early buyers in the token's first minute of life:
  $$\text{Score} = \text{rep\_buyer\_rate5} + 0.22 \cdot \text{rep\_best\_buyer\_rate5}$$

### Pillar 2: Anti-Sybil Jito Bundle Exclusion
- Tokens where `bundled_buys_count > 2.0` have a $>84\%$ probability of rug-pull dumping within 5 minutes of AMM migration.
- **Rule:** Filter out any token with `bundled_buys_count > 2.0` regardless of wallet score.

### Pillar 3: Causal 24h Market Activity Gate (Regime Adaptive)
- Solana memecoin liquidity is heavily regime-dependent. During market droughts ("cold regimes"), high-scoring tokens fail to reach $5\times$ because external retail liquidity is absent.
- **Rule:** Measure the rolling 24-hour baseline success rate:
  $$\text{rec\_r} = \frac{\text{Hits in last 24h}}{\text{Migrations in last 24h}}$$
  If $\text{rec\_r} < 0.04$ (less than 4% market hit rate), **force all predictions to $tp = 0$**.

### Pillar 4: AMM Liquidity Depth Floor ($a_{\text{sol}}$)
- After migration, check the actual SOL liquidity deposited into the Raydium AMM pool:
  $$\text{Pool Quality} = a_{\text{sol}} \ge 180 \text{ SOL}$$
- High-depth pools soften the miss downside: even when the token misses the $5\times$ target, deep pools retain residual value ($\text{final\_x} \approx 0.65–0.85$), making the miss cost only $-0.45\text{ SOL}$ instead of the default $-1.00\text{ SOL}$.

### Pillar 5: Convex Tail Step-Up ($tp = 5 \to tp = 7 \text{ or } 10$)
- Top leaderboard teams like Voropaew and Misha Shikhov achieved +117 to +199 SOL by selectively taking $tp = 7$ ($+5.70\text{ SOL}$) and $tp = 10$ ($+8.70\text{ SOL}$) on verified mega-pools.
- **Condition:** Step up *only* when:
  1. Score clears the 99.92th percentile.
  2. $a_{\text{sol}} \ge 180\text{ SOL}$.
  3. Zero dev wallet curve exits (`curve_inventory_exit_share == 0.0`).
  4. Conditional continuation probability $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$.
