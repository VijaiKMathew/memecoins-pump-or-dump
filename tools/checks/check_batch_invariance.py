"""One-token-one-decision audit (failure atlas F-08): batch invariance.

A token's tp must not depend on which other tokens are in the test file. We refit once on training
data, then score (a) the full test set and (b) the test set with a random subset removed, and
require identical tp for every surviving token.
"""

from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))



sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from tools.eval.starter2_features import build_frames, day_list
from tools.eval.starter2_model import LGB, SEEDS

ABS_THR = 0.35
MODEL_LEVEL = 5.0
TP_LEVEL = 5.0


def cascade(cols, trn):
    def f(val):
        X, Xv = trn[cols].astype(float), val[cols].astype(float)
        alive = trn.max_x.values >= 1.5
        p_alive = np.mean([lgb_fit(X, alive.astype(int), s).predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        y2 = (trn.max_x.values[alive] >= MODEL_LEVEL).astype(int)
        p2 = np.mean([lgb_fit(X[alive], y2, s).predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        return p_alive * p2
    return f


def lgb_fit(X, y, seed):
    import lightgbm as lgb
    return lgb.LGBMClassifier(random_state=seed, **LGB).fit(X, y)


def decide(p):
    return np.where(np.asarray(p) >= ABS_THR, TP_LEVEL, 0.0)


def main() -> int:
    TR, TE, _, ALL = build_frames(day_list())
    model = cascade(ALL, TR)
    full = TE.reset_index(drop=True)
    tp_full = decide(model(full))

    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(len(full), size=len(full) - 20, replace=False))
    sub = full.iloc[keep].reset_index(drop=True)
    tp_sub = decide(model(sub))

    same = np.array_equal(tp_full[keep], tp_sub)
    n_buy = int((tp_full > 0).sum())
    print(f"tokens: full={len(full)} subset={len(sub)} | takes full={n_buy} subset={int((tp_sub > 0).sum())}")
    if same:
        print("PASS: every surviving token's tp is unchanged after removing 20 tokens (batch invariant)")
        return 0
    diff = int((tp_full[keep] != tp_sub).sum())
    print(f"FAIL: {diff} tokens changed their tp when other tokens were removed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
