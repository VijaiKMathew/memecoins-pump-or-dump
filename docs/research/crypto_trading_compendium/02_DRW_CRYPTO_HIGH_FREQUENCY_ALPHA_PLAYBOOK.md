# DRW & High-Frequency Crypto Market Prediction: Top-10 Leaderboard & Alpha Engineering

**Competition:** DRW - Crypto Market Prediction ($25,000 USD)  
**Host:** DRW (Premier Global Algorithmic Trading & Market Making Firm)  
**Task:** High-frequency crypto signal extraction, order-flow forecasting, and noise filtering across proprietary quantitative features.  
**Official Metric:** Pearson Correlation Coefficient ($r$) across unseen forward market days.  

---

## 1. Top Leaderboard Architecture & Final Standings

| Rank | Team / Handle | Final Score ($r$) | Core Architecture & Paradigm | Key Breakthrough / Edge |
|:---:|:---|:---:|:---|:---|
| **1st** | **Tony271YnoT** (`tony271ynot`) | **0.13959** | **SGD-Trained 3-Layer MLP + Hybrid Loss** | Medoid Cluster Feature Reduction (600 $\to$ 40) + Custom $0.6\,\text{MSE} + 0.4\,\text{Corr}$ Loss |
| **2nd** | **Farukcan Saglam** | **0.11682** | GBDT Ensemble (XGBoost + CatBoost) | Non-linear interaction pruning, rank-averaged leaf predictions |
| **3rd** | **WangCai** | **0.11663** | Deep Residual MLP + LightGBM Blend | Cross-asset residualization, volatility normalization |
| **4th** | **Chirag Mc** | **0.11474** | TabNet + XGBoost | Sparse feature gating, temporal rolling Sharpe ratios |
| **5th** | **MLFINANCE** | **0.11116** | Purged GBDT + Quantile Gating | Strict regime partition, regime-conditional predictions |
| **6th** | **KIT** | **0.10999** | LightGBM + Ridge Regularizer | L1/L2 shrinkage on collinear signals, outlier winsorization |
| **7th** | **allforfirefly** | **0.10993** | 1D-CNN + MLP | Local pattern convolution over microstructure features |
| **8th** | **Bearspaw bros** | **0.10914** | CatBoost + Neural Attention | Missing-data encoding, feature correlation masking |
| **9th** | **Hitha arun** | **0.10824** | Multi-seed LightGBM | Bagged tree-depth restrictions to prevent leaf memorization |
| **10th**| **Tifyy** | **0.10706** | Gradient Boosting + Target Clipping | Extreme return clipping, symmetric loss optimization |

---

## 2. 1st Place Masterclass: Tony271YnoT (Score: 0.13959 vs 2nd Place 0.11682)

The 1st place competitor outperformed the entire global leaderboard by a massive **+0.0227 correlation margin** (a monumental gap in quantitative finance). The victory was built on two core innovations: **Cluster Medoid Feature Pruning** and **SGD Hybrid Objective Training**.

### 2.1 The Collinearity Bottleneck & Medoid Solution
In DRW's dataset, hundreds of features exhibited pairwise correlations $> 0.60–0.90$. Feeding all features into neural nets or tree models caused severe variance explosion and gradient confusion.

```mermaid
flowchart TD
    A["Raw Feature Space (500+ Highly Correlated Signals)"] --> B["Hierarchical Feature Clustering (Threshold r > 0.60)"]
    B --> C["Select Medoid of Each Cluster (~60 Representative Features)"]
    C --> D["Filter Near-Zero Target Correlation (abs r <= 1e-4)"]
    D --> E["SHAP Value Consistency Across 6-Fold CV (Top 40 Features)"]
    E --> F["Compact, Non-Collinear Feature Core (40 Features)"]
```

1. **Cluster Medoid Selection:** Instead of PCA (which destroys feature interpretability and spreads noise), the winner computed the correlation distance matrix $D_{ij} = 1 - |r_{ij}|$ and extracted the **medoid** (the single real feature closest to the center of each cluster). This slashed 500+ features down to 60.
2. **Correlation Screening:** Dropped signals with $|r_{\text{target}}| \le 10^{-4}$.
3. **Cross-Fold SHAP Consistency:** Trained an initial XGBoost over 6 Purged Time-Series folds; only features that ranked in the top 20 SHAP importance across **all 6 folds** were retained (~40 features).

### 2.2 Why Modern Optimizers Failed: The SGD + Hybrid Loss Discovery
Almost all deep learning practitioners default to Adam or AdamW. In DRW's noisy crypto regime:
- **Adam / AdamW failed:** The adaptive learning rate momentum tracked stochastic market noise spikes, destabilizing gradients and overfitting.
- **SGD with Momentum Succeeded:** Standard Stochastic Gradient Descent provided uniform, smooth gradient steps that acted as natural regularization.
- **Custom Hybrid Objective Function:**
  Standard MSE minimizes Euclidean distance but ignores directional correlation:
  $$\mathcal{L}_{\text{hybrid}} = 0.6 \cdot \text{MSE}(y, \hat{y}) + 0.4 \cdot (1 - \text{PearsonCorr}(y, \hat{y}))$$
  $$\text{PearsonCorr}(y, \hat{y}) = \frac{\sum (y - \bar{y})(\hat{y} - \bar{\hat{y}})}{\sqrt{\sum (y - \bar{y})^2 \sum (\hat{y} - \bar{\hat{y}})^2}}$$
  Training the 3-layer MLP on this objective boosted single-model score to **0.131 private**.

---

## 3. High-Frequency Alpha Engineering for BTC, ETH, and SOL

Top quantitative market makers at DRW, Optiver, and Jane Street look for specific market-microstructure dynamics:

### 3.1 Order Book Imbalance (OBI) & Micro-Price
$$\text{OBI}_t = \frac{V_{\text{bid}, 1} - V_{\text{ask}, 1}}{V_{\text{bid}, 1} + V_{\text{ask}, 1}}$$
$$\text{MicroPrice}_t = \frac{V_{\text{bid}, 1} \cdot P_{\text{ask}, 1} + V_{\text{ask}, 1} \cdot P_{\text{bid}, 1}}{V_{\text{bid}, 1} + V_{\text{ask}, 1}}$$
$$\text{Spread Press}_t = \frac{\text{MicroPrice}_t - \text{MidPrice}_t}{\text{MidPrice}_t}$$

### 3.2 Lead-Lag Spillovers (BTC $\to$ ETH $\to$ High-Beta Altcoins/SOL)
High-frequency order flow propagates in cascading tiers:
1. **Tier 1 (Liquidity Anchor):** BTC perpetual futures on Binance/Coinbase.
2. **Tier 2 (EVM / DeFi Anchor):** ETH perpetual futures.
3. **Tier 3 (High-Beta Momentum):** SOL and top meme/L1 tokens.

$$\text{Spillover}_{\text{SOL}, t} = R_{\text{SOL}, t} - \left(\alpha + \beta_1 R_{\text{BTC}, t-\Delta} + \beta_2 R_{\text{ETH}, t-\Delta}\right)$$
When BTC order books experience sudden taker buy aggression, altcoin market makers adjust quotes within milliseconds to seconds. Exploiting this lag window generates substantial Sharpe.

---

## 4. Code Pattern: Differentiable Pearson Correlation Loss in PyTorch

```python
import torch
import torch.nn as nn

class CorrelationMSEHybridLoss(nn.Module):
    def __init__(self, mse_weight=0.6, corr_weight=0.4, eps=1e-8):
        super().__init__()
        self.mse_weight = mse_weight
        self.corr_weight = corr_weight
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, pred, target):
        loss_mse = self.mse(pred, target)
        
        # Pearson correlation loss
        pred_centered = pred - torch.mean(pred)
        target_centered = target - torch.mean(target)
        
        covariance = torch.sum(pred_centered * target_centered)
        variance_pred = torch.sum(pred_centered ** 2)
        variance_target = torch.sum(target_centered ** 2)
        
        corr = covariance / (torch.sqrt(variance_pred * variance_target) + self.eps)
        loss_corr = 1.0 - corr
        
        return self.mse_weight * loss_mse + self.corr_weight * loss_corr
```
