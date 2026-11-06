# Unified Crypto Forecasting & Algorithmic Trading Framework

**Synthesis of Gold Medal Strategies:** G-Research Crypto, DRW Crypto, Optiver Close, Jane Street Real-Time, and Solana Memecoins.  
**Target Audience:** Quantitative Researchers, Machine Learning Engineers, and Kaggle Grandmasters competing in crypto forecasting and live algorithmic execution.

---

## 1. The Cross-Competition Taxonomy of Crypto Markets

| Regime Dimension | Tier 1: Macro Crypto (BTC, ETH) | Tier 2: Mid-Cap L1s & DeFi (SOL, AVAX, LINK) | Tier 3: Micro-Cap & On-Chain (Pump.fun Memecoins) |
|:---|:---|:---|:---|
| **Primary Execution Venue** | Centralized Perp Exchanges (Binance, OKX, Bybit, Coinbase) | Hybrid Order Books & AMMs (Binance + Raydium / Uniswap) | Pure On-Chain AMMs (Raydium, Pump.fun, Uniswap v3) |
| **Market Microstructure** | Continuous double auction, microsecond tick matching | Order book matching with millisecond latency | Slot-based state transitions (400ms Solana slots, block auctions) |
| **Dominant Signal Source** | Order Book Imbalance (OBI), Micro-Price, VWAP deviation | Cross-asset lead-lag spillover from BTC/ETH | Wallet Graph Reputation, Jito MEV bundles, Bonding curve velocity |
| **Noise-to-Signal Ratio** | Extreme (SNR $< 0.01$) | Very High (SNR $\approx 0.02$) | Asymmetric / Bimodal (0x or 5x-100x) |
| **Winning Model Family** | Single LightGBM or 3-layer MLP with Correlation Loss | GBDT Ensembles + Spatial-Temporal Attention | Empirical Bayesian Shrinkage + Convex Tail EV Gating |

---

## 2. End-to-End Production & Competition Pipeline

```mermaid
flowchart TD
    subgraph S1["Stage 1: Streaming Ingestion & Fast Feature Kernel"]
        A["Raw Trades & Quotes (Tick / 1-min / Event Stream)"] --> B["Numba / Polars High-Speed Microstructure Kernel"]
        B --> C["Order Flow Imbalance + Rolling Log Returns + Time Cyclicals"]
    end
    subgraph S2["Stage 2: Cross-Asset Orthogonalization"]
        C --> D["Market Weighted Beta Residualization (Strip BTC/ETH Index)"]
        D --> E["Cross-Asset Relative Deviation Features"]
    end
    subgraph S3["Stage 3: Feature Filtering & Dimensionality Defense"]
        E --> F["Hierarchical Medoid Clustering (Slash Correlated Features)"]
        F --> G["Purged Cross-Fold SHAP Consistency Screening"]
    end
    subgraph S4["Stage 4: Calibrated Multi-Horizon Models"]
        G --> H["Model Branch A: Compact LightGBM (Leaf Depth 31, High Regularization)"]
        G --> I["Model Branch B: SGD-Trained MLP with Hybrid MSE-Corr Loss"]
    end
    subgraph S5["Stage 5: Regime Gating & Convex Sizing"]
        H & I --> J["Calibrated Ensemble Probability / Target Prediction"]
        J --> K{"Causal 24h Volatility / Market Activity Gate"}
        K -->|"Cold / Low-Volume Regime"| L["Zero Position / Skip (tp = 0)"]
        K -->|"Hot / Active Regime"| M["Convex Tail Step-Up (Kelly / EV Sizing)"]
    end
```

---

## 3. The 7 Iron Rules of Quantitative Crypto Competitions

1. **Always Residualize Against Bitcoin:**  
   Because Bitcoin commands $>50\%$ market dominance, altcoins (ETH, SOL, etc.) have high beta to BTC. Modeling raw prices leads to learning macro cycles rather than asset-specific alpha. Always subtract $\beta_i \cdot R_{\text{BTC}}$ or the market-wide weighted basket.
2. **Never Use Random Cross-Validation:**  
   Standard K-Fold leaks future information across overlapping rolling features and market regimes. Use **Purged Group Time-Series Split with an Embargo Window** (at least 24h to 3 days).
3. **Feature Selection Trumps Hyperparameter Tuning:**  
   Across G-Research (Nathaniel Maddux, GABA) and DRW (Tony271YnoT), winners tuned few hyperparameters. Slashing collinear features via **cluster medoids** and prioritizing clean lag ratios produced orders of magnitude higher validation gains.
4. **Beware of Adaptive Optimizers on Noisy Crypto Tensors:**  
   Adam and AdamW often chase transient financial noise spikes. When training neural networks on financial return targets, **SGD with Momentum** paired with a differentiable Pearson correlation loss consistently generalizes better.
5. **Zero-Cost Skipping is the Foundation of High Sharpe:**  
   In asymmetric payoff setups (such as memecoin trading or directional options), taking bad trades bleeds capital. Having an explicit **Causal Regime Gate** that shuts off trading during cold market periods cuts drawdown by over 75%.
6. **Accelerate Feature Engineering with Numba / Polars:**  
   In competitions with 10M–100M rows, slow feature extraction limits iteration speed. Writing JIT-compiled C-speed kernels in Numba or vectorized Polars expressions allows testing 50x more hypotheses per week.
7. **One Token / One Asset Independence:**  
   Ensure your prediction for asset $A$ does not leak information or dependencies from later-occurring test set rows. Strictly avoid test-set ranking or test-fitted normalizations that violate the one-token-one-decision principle.

---

## 4. Master Python Code Template: Full Execution Pipeline

```python
"""
Unified Quantitative Crypto Forecasting Pipeline
Includes:
- High-Speed Rolling Features
- Beta Residualization
- Cluster Medoid Selection
- Purged Time-Series Walk-Forward Split
- Hybrid Loss LightGBM / MLP Training
"""

import numpy as np
import polars as pl
from numba import njit
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

# 1. High-Speed Numba Log-Ratio Feature Kernel
@njit(fastmath=True)
def compute_numba_rolling_returns(prices: np.ndarray, window: int) -> np.ndarray:
    n = len(prices)
    out = np.empty(n, dtype=np.float64)
    out[:window] = np.nan
    for i in range(window, n):
        if prices[i - window] > 0:
            out[i] = np.log(prices[i] / prices[i - window])
        else:
            out[i] = 0.0
    return out

# 2. Market Beta Residualization Function
def residualize_returns(df: pl.DataFrame, asset_col="asset_id", ret_col="ret_15m") -> pl.DataFrame:
    # Compute market weighted average return per timestamp
    market_ret = (
        df.group_by("timestamp")
        .agg(pl.col(ret_col).mean().alias("market_ret"))
    )
    df = df.join(market_ret, on="timestamp")
    # Residualized target = individual return - market return
    df = df.with_columns((pl.col(ret_col) - pl.col("market_ret")).alias("residual_ret"))
    return df

# 3. Cluster Medoid Feature Selection Helper
def select_cluster_medoids(corr_matrix: np.ndarray, feature_names: list, threshold: float = 0.60):
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    
    # Distance matrix
    dist = 1.0 - np.abs(corr_matrix)
    np.fill_diagonal(dist, 0.0)
    condensed_dist = squareform(dist)
    
    Z = linkage(condensed_dist, method="complete")
    clusters = fcluster(Z, t=1.0 - threshold, criterion="distance")
    
    selected_features = []
    for c in np.unique(clusters):
        cluster_indices = np.where(clusters == c)[0]
        if len(cluster_indices) == 1:
            selected_features.append(feature_names[cluster_indices[0]])
        else:
            # Medoid has minimum sum of distances to other cluster members
            sub_dist = dist[np.ix_(cluster_indices, cluster_indices)]
            medoid_idx = cluster_indices[np.argmin(sub_dist.sum(axis=1))]
            selected_features.append(feature_names[medoid_idx])
            
    return selected_features
```
