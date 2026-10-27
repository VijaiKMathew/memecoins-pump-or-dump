

# archives_ht_cpu

## markdown
# Memecoins — archives et entraînement CPU

Candidat HT issu de la comparaison chronologique locale. Variables et cascade
adaptées de la référence officielle de [Parrot Explorator](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-2-full-feature-model).
L'archive officielle est chargée explicitement pour entraîner le modèle et
construire les historiques. Aucun label du bloc évalué ne contribue à ses
variables ; résolution d'une heure, purge UTC de deux heures en calibration.

Cinq graines, cascade 1,5× puis 5×, profondeur historique 1 %. Chaque décision
est indépendante des futurs tokens du test. Aucun modèle préentraîné, aucun
accès réseau. Joindre les données de compétition, CPU, Internet désactivé.
Le notebook écrit `submission.csv`, sans l'envoyer. Les scores de développement
ne garantissent pas les scores futurs.
## Tape features

Read one day at a time, only the columns needed. The curve tape also contains reverted
transactions (`failed = 1`, zero amounts) — they are dropped for every price or volume number
and counted separately as `curve_failed`, because a curve where half the buys bounced is a
crowded one, and that is information too.
## Launch features

Everything that was true before the token ever traded: how the creation transaction was built,
how much rode along in the bundle, what the deployer kept, the shape of the name. Slot and
creation time are deliberately left out — they encode the calendar, not the launch.

## code (trimmed)
```
import os, glob, gc, re, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

COST, WIN, EMBARGO, K = 0.3, 3600, 3600, 5
DATA = next(p for p in ['/kaggle/input/competitions/memecoins-pump-or-dump', 'data'] if os.path.exists(p))
current_input = pd.read_csv(f'{DATA}/train.csv')
archive_input = pd.read_csv(f'{DATA}/train_archive.csv')
assert not set(current_input.mint) & set(archive_input.mint)
train = pd.concat([archive_input, current_input], ignore_index=True)
test = pd.read_csv(f'{DATA}/test.csv')
train = train.rename(columns={'finalx': 'final_x'})            # older files used this name
for _d in (train, test):                                           # day = UTC day of the migration time
    _d['day'] = pd.to_datetime(_d.mt, unit='s').dt.strftime('%Y-%m-%d')

def pnl(tp, max_x, final_x, cost=COST):
    tp = np.asarray(tp, float)
    hit  = (max_x >= tp) & (tp > 0)
    held = np.maximum(final_x - 1 - cost, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - cost, held))

CURVE_COLS = ['failed', 'mint', 'ts_rel', 'tx_idx', 'direction', 'sol', 'new_price', 'wallet']
AMM_COLS   = ['mint', 'ts_rel', 'tx_idx', 'direction', 'sol', 'new_price', 'signing_wallet']
if os.path.exists(f'{DATA}/trades'):
    DAYS = [(d.split('=')[-1], f'{d}/pumpfun_all_swaps.parquet', f'{d}/pumpswap_all_swaps.parquet')
            for d in sorted(glob.glob(f'{DATA}/trades/day=*'))]
else:
    DAYS = [(os.path.basename(f)[4:14], f, f.replace('pumpfun_all_swaps', 'pumpswap_all_swaps'))
            for f in sorted(glob.glob(f'{DATA}/day_*_pumpfun_all_swaps.parquet'))]
print(f'{len(DAYS)} days of tape | train {len(train)} | test {len(test)}')
def tape_features(c, a):
    for df in (c, a):
        df['is_buy'] = df.direction.astype(str).str.upper().str.startswith('B').astype(np.int8)
        df['price']  = df.new_price          # pool price from reserves after the trade — never sol/tok of the trade
    a = a.sort_values('mint', kind='stable'); g = a.groupby('mint')      # rows arrive in chain order (slot, transaction, swap) — keep it, never re-sort by the second
    F = pd.DataFrame(index=g.size().index)
    # volume and participation in the first minute
    F['amm_n'] = g.size(); F['amm_sol'] = g.sol.sum(); F['amm_uw'] = g.wallet.nunique()
    F['trades_per_wallet'] = F.amm_n / F.amm_uw.replace(0, np.nan)
    ws = a.groupby(['mint', 'wallet']).sol.sum()
    F['amm_top1'] = ws.groupby('mint').max() / ws.groupby('mint').sum().replace(0, np.nan)
    # is money still arriving when you decide?
    late, early = a[a.ts_rel >= 45], a[a.ts_rel < 15]
    F['late_sol'] = late.groupby('mint').sol.sum()
    F['late_over_early'] = F.late_sol / early.groupby('mint').sol.sum().replace(0, np.nan)
    F['late_buyshare'] = late[late.is_buy == 1].groupby('mint').sol.sum() / F.late_sol.replace(0, np.nan)
    tail = a[a.ts_rel > 30]
    F['tail_buyshare'] = tail[tail.is_buy == 1].groupby('mint').sol.sum() / tail.groupby('mint').sol.sum().replace(0, np.nan)
    seen = early.groupby('mint').wallet.apply(set); lateW = late.groupby('mint').wallet.apply(set)
    F['fresh_wallets'] = pd.Series({m: len(s - seen.get(m, set())) for m, s in lateW.items()})
    # who is leaving: early buyers that already sold within the minute
    buyers = a[(a.ts_rel <= 15) & (a.is_buy == 1)].groupby('mint').wallet.apply(set)
    sellers = a[a.is_buy == 0].groupby('mint').wallet.apply(set)
    F['flip_rate'] = pd.Series({m: len(s & sellers.get(m, set())) / max(len(s), 1) for m, s in buyers.items()})
    buys = a[a.is_buy == 1]
    F['buy_max'] = buys.groupby('mint').sol.max()
    F['whale_buys'] = buys[buys.sol >= 5].groupby('mint').size().reindex(F.index).fillna(0)
    # price path inside the window
    F['p_first'] = g.price.first(); F['p_last'] = g.price.last(); F['p_max'] = g.price.max()
    F['ret60'] = F.p_last / F.p_first.replace(0, np.nan)
    F['runup'] = F.p_max / F.p_first.replace(0, np.nan)
    F['at_high'] = F.p_last / F.p_max.replace(0, np.nan)
    F['vol'] = a.assign(lp=np.log(a.price.replace(0, np.nan))).groupby('mint').lp.std()
    aa = a[a.price > 0].copy()
    aa['dlp'] = aa.groupby('mint').price.transform(lambda s: np.log(s).diff())
    aa['signed'] = np.where(aa.is_buy == 1, aa.sol, -aa.sol)
    aa = aa.dropna(subset=['dlp'])
    F['impact_per_sol'] = ((aa.signed * aa.dlp).groupby(aa.mint).sum()
                           / (aa.signed ** 2).groupby(aa.mint).sum().replace(0, np.nan))
    # the curve phase
    ok = c[c.failed == 0]
    F['curve_sol'] = ok.groupby('mint').sol.sum()
    F['curve_uw'] = ok.groupby('mint').wallet.nunique()
    F['curve_dur'] = -ok.groupby('mint').ts_rel.first()
    F['curve_failed'] = c[c.failed != 0].groupby('mint').size().reindex(F.index).fillna(0)
    F['migration_pop'] = F.p_first / ok.groupby('mint').price.last().replace(0, np.nan)
    return F.drop(columns=['p_first', 'p_last', 'p_max'])

t0 = time.time(); frames = []
for i, (day, cp, ap) in enumerate(DAYS, 1):
    c = pd.read_parquet(cp, columns=CURVE_COLS)
    a = pd.read_parquet(ap, columns=AMM_COLS).rename(columns={'signing_wallet': 'wallet'})
    frames.append(tape_features(c, a).reset_index().rename(columns={'index': 'mint'}))
    del c, a; gc.collect()
    if i % 10 == 0 or i == len(DAYS): print(f'  tape {i}/{len(DAYS)} ({time.time()-t0:.0f}s)', flush=True)
TAPE = pd.concat(frames, ignore_index=True)
cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv').drop_duplicates('mint')
name = cre.name.fillna('').astype(str); sym = cre.symbol.fillna('').astype(str)
bs = cre.bundle_structure.fillna('').astype(str)
M = pd.DataFrame({'mint': cre.mint})
M['name_len'] = name.str.len(); M['symbol_len'] = sym.str.len()
M['name_upper'] = name.apply(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
M['name_eq_symbol'] = (name.str.lower().str[:4] == sym.str.lower().str[:4]).astype(int)
M['bs_ops'] = bs.str.split().str.len(); M['bs_len'] = bs.str.len()
M['bs_buys'] = bs.apply(lambda s: len(re.findall(r'\dB\d', s)))
amt = bs.apply(lambda s: [int(x) for x in re.findall(r':(\d{6,})', s)])
M['bs_amt_sum'] = amt.apply(lambda v: float(np.sum(v)) if v else 0.0)
M['bs_amt_max'] = amt.apply(lambda v: float(np.max(v)) if v else 0.0)
for c_ in ['gas_used', 'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes',
           'creation_ix_index', 'pf_program_index', 'direct_pf_invocation', 'is_cashback_enabled',
           'bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance']:
    if c_ in cre.columns: M[c_] = pd.to_numeric(cre[c_], errors='coerce').values
M['token2022'] = (~cre.token_program.fillna('').astype(str).str.startswith('Tokenkeg')).astype(int)
M['created_ts'] = cre.created_ts.values

def prep(df):
    d = df.merge(TAPE, on='mint', how='left').merge(M, on='mint', how='left')
    d['age_s'] = d.mt - d.created_ts
    return d.sort_values('mt', kind='stable').reset_index(drop=True)      # stable: same-second tokens keep their order
TR, TE = prep(train), prep(test)
FE = [c for c in list(TAPE.columns) + list(M.columns) if c not in ('mint', 'created_ts')] + ['age_s']
print(f'{len(FE)} features | train {len(TR)} | test {len(TE)}')
AMM_MIN = ['mint', 'ts_rel', 'direction', 'sol', 'signing_wallet']
t0 = time.time(); edges = []
for _, _, ap in DAYS:
    a = pd.read_parquet(ap, columns=AMM_MIN).rename(columns={'signing_wallet': 'wallet'})
    a = a[a.direction.astype(str).str.upper().str.startswith('B') & (a.ts_rel <= 60)]
    edges.append(a.groupby(['mint', 'wallet'], as_index=False).sol.sum())
    del a; gc.collect()
E = pd.concat(edges, ignore_index=True)
print(f'{len(E):,} (token, wallet) edges, {E.wallet.nunique():,} wallets ({time.time()-t0:.0f}s)')


"""Full-feature reference with fold-specific label availability and midnight purges.

Local inputs are exported features and wallet edges, never fitted estimators.
The corrected notebook reconstructs these inputs from the raw attached data.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import resource
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

REPF = ['w_known', 'w_hit_max', 'w_hit_mean', 'w_hit_top3', 'w_elite_n', 'w_elite_share']
DEPTHS = (.5, 1., 2., 5.)


def before_day(frame, day):
    midnight = int(pd.Timestamp(day, tz='UTC').timestamp())
    return frame[(frame.day < day) & (frame.mt <= midnight - 7200)].copy()


class WalletHistory:
    def __init__(self, edges):
        work = edges[['mint', 'wallet', 'sol']].copy()
        category = pd.Categorical(work.wallet)
        work['wid'] = category.codes.astype('int64')
        self.n_wallets = len(category.categories)
        self.by_mint = {m: (g.wid.to_numpy(copy=True), g.sol.to_numpy(dtype=float, copy=True))
                        for m, g in work.groupby('mint', sort=False)}
        self.cache = {}

    def features(self, train, validation):
        if not train.mint.is_unique or not validation.mint.is_unique or set(train.mint) & set(validation.mint):
            raise ValueError('Train and validation must have unique disjoint tokens')
        # Validation labels are deliberately neither read nor hashed.
        h = hashlib.sha256(pd.util.hash_pandas_object(train[['mint', 'mt', 'max_x']], index=False).values.tobytes())
        h.update(pd.util.hash_pandas_object(validation[['mint', 'mt']], index=False).values.tobytes())
        key = h.hexdigest()
        if key in self.cache:
            return tuple(x.copy() for x in self.cache[key])
        tok = pd.concat([train[['mint', 'mt', 'max_x']],
                         validation[['mint', 'mt']].assign(max_x=np.nan)], ignore_index=True)
        tok = tok.sort_values('mt', kind='stable').reset_index(drop=True)
        appear = np.zeros(self.n_wallets, np.int32)
        hit = np.zeros(self.n_wallets, np.int32)
        mts, mxs, mints = tok.mt.to_numpy(), tok.max_x.to_numpy(), tok.mint.to_numpy()
        out = np.full((len(tok), len(REPF)), np.nan)
        j = 0
        for i in range(len(tok)):
            while j < len(tok) and mts[j] <= mts[i] - 3600:
                if not np.isnan(mxs[j]):
                    prior = self.by_mint.get(mints[j])
                    if prior is not None:
                        np.add.at(appear, prior[0], 1)
                        if mxs[j] >= 5:
                            np.add.at(hit, prior[0], 1)
                j += 1
            w = self.by_mint.get(mints[i])
            if w is None:
                continue
            wid, sol = w
            ap = appear[wid]
            known = ap >= 3
            if known.sum() == 0:
                out[i] = [0, 0, 0, 0, 0, 0]
                continue
            rate = hit[wid][known] / ap[known]
            elite = (ap >= 5) & (hit[wid] >= 1)
            out[i] = [int(known.sum()), float(rate.max()), float(rate.mean()),
                      float(np.sort(rate)[-3:].mean()), int(elite.sum()),
                      float(sol[elite].sum() / max(sol.sum(), 1e-9))]
        result = pd.DataFrame(out, columns=REPF)
        result['mint'] = mints
        result = result.set_index('mint')
        pair = (result.loc[train.mint].reset_index(), result.loc[validation.mint].reset_index())
        self.cache[key] = pair
        return tuple(x.copy() for x in pair)


def reference_pnl(target, maximum, final):
    target = np.asarray(target, float)
    return np.where(target == 0, 0., np.where(maximum >= target, target - 1.3,
                                             np.maximum(final - 1.3, -1)))


class CorrectedReference:
    def __init__(self, metadata, edges):
        self.fe = metadata['FE']
        self.all = self.fe + REPF
        self.params = metadata['LGB']
        self.seeds = metadata['SEEDS']
        self.history = WalletHistory(edges)

    def predict(self, train, validation, stack):
        if stack == 'features':
            columns = self.fe
        else:
            rep_train, rep_validation = self.history.features(train, validation)
            train = train.merge(rep_train, on='mint', how='left', validate='one_to_one')
            validation = validation.merge(rep_validation, on='mint', how='left', validate='one_to_one')
            columns = self.all
        x, xv = train[columns].astype(float), validation[columns].astype(float)
        if stack != 'cascade':
            y = train.max_x.ge(5).astype(int)
            return np.mean([lgb.LGBMClassifier(random_state=s, **self.params).fit(x, y)
                            .predict_proba(xv)[:, 1] for s in self.seeds], axis=0)
        alive = train.max_x.ge(1.5).to_numpy()
        p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **self.params).fit(x, alive.astype(int))
                           .predict_proba(xv)[:, 1] for s in self.seeds], axis=0)
        if alive.sum() < 500:
            return p_alive
        y2 = train.max_x.to_numpy()[alive] >= 5
        p2 = np.mean([lgb.LGBMClassifier(random_state=s, **self.params).fit(x[alive], y2.astype(int))
                      .predict_proba(xv)[:, 1] for s in self.seeds], axis=0)
        return p_alive * p2

    def thresholds(self, train, stack):
        calibration_start = sorted(train.day.unique())[-5]
        calibration = train[train.day >= calibration_start].reset_index(drop=True)
        old = before_day(train, calibration_start)
        p = self.predict(old, calibration, stack)
        return {q: float(np.quantile(p, 1 - q / 100)) for q in DEPTHS}

    def walk(self, train, stack):
        days = sorted(train.day.unique())
        start = max(10, len(days) - 16)
        rows = []
        for day in days[start:]:
            validation = train[train.day == day].reset_index(drop=True)
            trn = before_day(train, day)
            if len(trn) < 1500 or len(validation) < 50 or trn.day.nunique() <= 10:
                continue
            threshold = self.thresholds(trn, stack)
            p = self.predict(trn, validation, stack)
            for q in DEPTHS:
                target = np.where(p >= threshold[q], 5., 0.)
                rows.append(dict(day=day, q=q, n=int((target > 0).sum()),
                                 hits=int(((target > 0) & validation.max_x.ge(5)).sum()),
                                 score=float(reference_pnl(target, validation.max_x, validation.final_x).sum())))
            print(f'Corrected {stack} {day}: {rows[-3]["score"]:+.2f} at depth 1%', flush=True)
        return pd.DataFrame(rows)


def run_from_frames(train, test, edges, metadata, output_dir):
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference = CorrectedReference(metadata, edges)
    summary = {}
    for stack in ['features', 'reputation', 'cascade']:
        result = reference.walk(train, stack)
        result.to_csv(output / f'validation_{stack}.csv', index=False)
        summary[stack] = {str(q): dict(score=float(g.score.sum()), takes=int(g.n.sum()),
                                      positive_days=int(g.score.gt(0).sum()), days=len(g))
                          for q, g in result.groupby('q')}
    threshold = reference.thresholds(train, 'cascade')[1.]
    p = reference.predict(train, test, 'cascade')
    target = np.where(p >= threshold, 5., 0.)
    pd.DataFrame({'mint': test.mint, 'tp': target}).to_csv(output / 'submission.csv', index=False)
    pd.DataFrame({'mint': test.mint, 'score': p, 'threshold': threshold, 'tp': target}).to_csv(output / 'predictions_test.csv', index=False)
    report = dict(summary=summary, corrected_label_availability=True, midnight_utc_purge=True,
                  seeds=reference.seeds, params=reference.params, test_tokens=len(test),
                  test_takes=int((target > 0).sum()), threshold=threshold,
                  seconds=time.perf_counter() - started,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    (output / 'resultats.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('/workspace/memecoins-official-cache'))
    parser.add_argument('--output', type=Path, default=Path('resultats/reference_corrigee'))
    args = parser.parse_args()
    train = pd.read_parquet(args.cache / 'train_base.parquet')
    test = pd.read_parquet(args.cache / 'test_base.parquet')
    edges = pd.read_parquet(args.cache / 'wallet_edges.parquet')
    metadata = json.loads((args.cache / 'metadata.json').read_text())
    run_from_frames(train, test, edges, metadata, args.output)


"""Two fixed archive ablations of the unchanged V1 cascade."""
from pathlib import Path
import argparse
import json
import resource
import time
import numpy as np
import pandas as pd


class ArchiveHistory:
    def __init__(self, history, archive):
        if not archive.mint.is_unique:
            raise ValueError('Archive tokens must be unique')
        self.history=history
        self.archive=archive[['mint','mt','max_x']].copy()

    def features(self,train,validation):
        if len(train)==0:
            raise ValueError('Nonempty training required')
        context=self.archive[(self.archive.mt<=train.mt.max()) &
            ~self.archive.mint.isin(train.mint) & ~self.archive.mint.isin(validation.mint)]
        combined=pd.concat([context,train[['mint','mt','max_x']]],ignore_index=True)
        a,b=self.history.features(combined,validation)
        a=a.set_index('mint').loc[train.mint].reset_index()
        return a,b


class ArchiveReference(CorrectedReference):
    def __init__(self,metadata,edges,archive):
        super().__init__(metadata,edges)
        self.history=ArchiveHistory(self.history,archive)


def run_archive(current,archive,test,edges,metadata,output_dir):
    started=time.perf_counter()
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    if set(current.mint)&set(archive.mint) or set(test.mint)&set(archive.mint):
        raise ValueError('Archive must be disjoint from current train and test')
    if archive.mt.max()>=current.mt.min():
        raise ValueError('Archive must precede current training data')
    model=ArchiveReference(metadata,edges,archive)
    pool=pd.concat([archive,current],ignore_index=True).sort_values('mt',kind='stable').reset_index(drop=True)
    rows=[]
    for day in sorted(current.day.unique())[-16:]:
        val=current[current.day==day].reset_index(drop=True)
        for name,source in [('H_histoires',current),('HT_entrainement',pool)]:
            train=before_day(source,day)
            threshold=model.thresholds(train,'cascade')[1.]
            p=model.predict(train,val,'cascade')
            tp=np.where(p>=threshold,5.,0.)
            rows.append(dict(candidate=name,day=day,score=float(reference_pnl(tp,val.max_x,val.final_x).sum()),
                takes=int((tp>0).sum()),hits=int(((tp>0)&val.max_x.ge(5)).sum()),
                train_tokens=len(train),threshold=threshold))
            print(rows[-1],flush=True)
            pd.DataFrame({'mint':val.mint,'probability':p,'tp':tp}).to_csv(output/f'predictions_{name}_{day}.csv',index=False)
            pd.DataFrame(rows).to_csv(output/'validation.csv',index=False)
    final={}
    for name,source in [('H_histoires',current),('HT_entrainement',pool)]:
        threshold=model.thresholds(source,'cascade')[1.]
        p=model.predict(source,test,'cascade')
        tp=np.where(p>=threshold,5.,0.)
        pd.DataFrame({'mint':test.mint,'tp':tp}).to_csv(output/f'submission_{name}.csv',index=False)
        pd.DataFrame({'mint':test.mint,'probability':p,'tp':tp}).to_csv(output/f'predictions_test_{name}.csv',index=False)
        final[name]=dict(takes=int((tp>0).sum()),threshold=threshold,train_tokens=len(source))
    report=dict(seconds=time.perf_counter()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        archive_tokens=len(archive),current_tokens=len(current),test_tokens=len(test),final=final,metadata=metadata)
    (output/'runtime.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('/workspace/memecoins-archive-cache'))
    parser.add_argument('--output',type=Path,default=Path('resultats/archives'))
    args=parser.parse_args()
    run_archive(pd.read_parquet(args.cache/'current.parquet'),pd.read_parquet(args.cache/'archive.parquet'),
        pd.read_parquet(args.cache/'test.parquet'),pd.read_parquet('/workspace/memecoins-official-cache/wallet_edges.parquet'),
        json.loads((args.cache/'metadata.json').read_text()),args.output)

ARCHIVE=TR[TR.mint.isin(archive_input.mint)].reset_index(drop=True)
CURRENT=TR[TR.mint.isin(current_input.mint)].reset_index(drop=True)
assert ARCHIVE.mt.max()<CURRENT.mt.min(), 'Archive must precede current training data'
METADATA=dict(FE=FE,SEEDS=[0,1,2,3,4],LGB=dict(n_estimators=400,learning_rate=.05,
 num_leaves=31,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.7,
 verbose=-1,n_jobs=4))
OUTPUT=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
POOL=pd.concat([ARCHIVE,CURRENT],ignore_index=True).sort_values('mt',kind='stable').reset_index(drop=True)
assert POOL.mint.is_unique and not set(POOL.mint)&set(TE.mint)
model=ArchiveReference(METADATA,E,ARCHIVE)
threshold=model.thresholds(POOL,'cascade')[1.]
probability=model.predict(POOL,TE,'cascade')
tp=np.where(probability>=threshold,5.,0.)
submission=pd.DataFrame({'mint':TE.mint,'tp':tp})
sample=pd.read_csv(f'{DATA}/sample_submission.csv')
assert submission.mint.is_unique and set(submission.mint)==set(sample.mint)
assert ((submission.tp==0)|submission.tp.between(3,100)).all()
submission.to_csv(OUTPUT/'submission.csv',index=False)
pd.DataFrame({'mint':TE.mint,'probability':probability,'tp':tp}).to_csv(OUTPUT/'predictions.csv',index=False)
print(len(submission),'tokens,',int((tp>0).sum()),'positions; threshold',threshold)
print('Peak RSS MiB:',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
```


# causal_reference_benchmark

## markdown
# Pumpfun Causal Reference Benchmark

A benchmark adaptation of kozykappa: two reach models, two conditional Huber missed-return models and fractional take-profit choices. Histories and training enforce the two-hour availability gap. Creator recurrence, dynamic feature selection and whole-day ranking are removed. The fixed raw-probability policy matches our prior repaired-reference experiment.

All models train from the current attached dataset during execution. CPU only, internet
disabled, no external data, pretrained weights, token overrides or outcome lookups.
Policy: `{"margin": 0, "cap": 10, "calibration": "raw", "top_k": null}`.

Historical results informed research and are not untouched holdout scores. This candidate
is frozen after the first October 1 low-TP evaluations; it is part of an adaptive Kaggle
research cycle, not an independent model-selection trial.

Feature extraction / reference components are adapted with attribution from
[kozykappa](https://www.kaggle.com/code/kozykappa/pump-fun-prediction-with-lb-score-6-67892).


## code (trimmed)
```
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='4'
"""Causal snapshot features and CPU models for the organizer's exact payoff."""
from pathlib import Path
import gc
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

WSOL = 'So11111111111111111111111111111111111111112'
LEVELS = np.array([3., 3.5, 4., 5., 7.5, 10., 15., 20., 30., 50., 100.])
BASE = ['pre_total', 'pre_failed', 'age_s', 'dev_balance', 'bundled_buys']

def payoff(tp, max_x, finalx):
    tp = np.asarray(tp, dtype=float)
    if not np.all(np.isfinite(tp) & ((tp == 0) | ((tp >= 3) & (tp <= 100)))):
        raise ValueError('Invalid TP')
    return np.where(tp == 0, 0., np.where(np.asarray(max_x) >= tp, tp - 1.3,
                    np.maximum(np.asarray(finalx) - 1.3, -1.)))

def tape_path(root, day, name):
    root = Path(root)
    paths = [root/f'day_{day}_{name}_all_swaps.parquet', root/'trades'/f'day={day}'/f'{name}_all_swaps.parquet']
    return next(p for p in paths if p.exists())

def prepare_tape(d, amm):
    d = d.loc[(d.ts_rel <= 60) & ((d.ts_rel >= 0) if amm else True)].copy()
    if amm:
        d = d.rename(columns={'signing_wallet': 'wallet'})
        reverse = d.base_token.str.strip().eq(WSOL)
        d['buy'] = d.direction.str.upper().str.startswith('B') ^ reverse
        sol_r = np.where(reverse, d.pool_base_token_reserves_after, d.pool_quote_token_reserves_after).astype(float)
        tok_r = np.where(reverse, d.pool_quote_token_reserves_after, d.pool_base_token_reserves_after).astype(float)
        d['depth'] = sol_r / 1e9
        d['price'] = np.divide(sol_r, tok_r, out=np.full(len(d), np.nan), where=tok_r>0) / 1000
    else:
        d['buy'] = d.direction.str.lower().str.startswith('b')
        d['price'] = d.virtual_sol_balance_after / d.virtual_token_balance_after.replace(0, np.nan) / 1000
    d['signed'] = np.where(d.buy, d.sol, -d.sol)
    d['buy_sol'] = np.where(d.buy, d.sol, 0.)
    d['sell_sol'] = np.where(~d.buy, d.sol, 0.)
    d['buy_tok'] = np.where(d.buy, d.tok, 0.)
    d['sell_tok'] = np.where(~d.buy, d.tok, 0.)
    return d.sort_values(['mint', 'ts_rel', 'slot', 'tx_idx'], kind='stable')

def aggregate(d, prefix, detailed=True):
    g = d.groupby('mint', sort=False)
    f = g.agg(n=('sol','size'), volume=('sol','sum'), wallets=('wallet','nunique'),
              buys=('buy_sol','sum'), sells=('sell_sol','sum'), net=('signed','sum'),
              largest=('sol','max'), median=('sol','median'), first=('price','first'),
              last=('price','last'), high=('price','max'), low=('price','min'),
              t_first=('ts_rel','min'), t_last=('ts_rel','max'))
    f['pressure'] = f.buys / f.volume.replace(0,np.nan)
    f['return'] = f['last']/f['first']
    f['at_high'] = f['last']/f.high
    f['range'] = f.high/f.low
    f['trades_per_wallet'] = f.n / f.wallets
    if detailed:
        w = d.groupby(['mint','wallet'], sort=False).agg(volume=('sol','sum'), buys=('buy_sol','sum'), sells=('sell_sol','sum'))
        share = w.volume / w.groupby(level=0).volume.transform('sum').replace(0,np.nan)
        f['hhi'] = share.pow(2).groupby(level=0).sum()
        f['top1'] = share.groupby(level=0).max()
        f['top3'] = share.groupby(level=0).nlargest(3).groupby(level=0).sum()
        f['roundtrips'] = ((w.buys>0)&(w.sells>0)).groupby(level=0).sum()/f.wallets
        f['unique_buyers'] = d[d.buy].groupby('mint').wallet.nunique()
        f['unique_sellers'] = d[~d.buy].groupby('mint').wallet.nunique()
        f['largest_buy'] = d[d.buy].groupby('mint').sol.max()
        f['largest_sell'] = d[~d.buy].groupby('mint').sol.max()
        logp = np.log(d.price.where(d.price>0))
        ret = logp.groupby(d.mint).diff()
        f['rv'] = ret.pow(2).groupby(d.mint).sum().pow(.5)
        dd = d.price/d.groupby('mint').price.cummax()-1
        f['max_drawdown'] = dd.groupby(d.mint).min()
        f['slot_peak'] = d.groupby(['mint','slot']).size().groupby(level=0).max()/f.n
        if 'fee_payer' in d:
            f['sponsored_share'] = (d.fee_payer!=d.wallet).groupby(d.mint).mean()
    if 'depth' in d:
        f['depth_last'] = g.depth.last()
        f['depth_change'] = g.depth.last()/g.depth.first()
    return f.add_prefix(prefix+'_')

def one_day(root, day):
    common = ['mint','ts_rel','slot','tx_idx','direction','sol','tok','fee_payer']
    c = pd.read_parquet(tape_path(root,day,'pumpfun'), columns=common+['wallet','failed','virtual_sol_balance_after','virtual_token_balance_after'])
    a = pd.read_parquet(tape_path(root,day,'pumpswap'), columns=common+['signing_wallet','base_token','pool_base_token_reserves_after','pool_quote_token_reserves_after'])
    c = prepare_tape(c,False); a = prepare_tape(a,True)
    ok = c[c.failed==0]
    f = aggregate(ok,'curve').join(aggregate(a,'amm'),how='outer')
    f['curve_failed'] = c[c.failed!=0].groupby('mint').size()
    f['curve_failed_buys'] = c[(c.failed!=0)&c.buy].groupby('mint').size()
    for lo,hi in [(0,5),(5,15),(15,30),(30,45),(45,60)]:
        # Exactly 60 belongs to the final window; other boundaries to their right window.
        z = a[(a.ts_rel>=lo)&((a.ts_rel<=hi) if hi==60 else (a.ts_rel<hi))]
        f = f.join(aggregate(z,f'amm_{lo}_{hi}',False))
    for sec in [60,600]:
        f = f.join(aggregate(ok[ok.ts_rel>=-sec],f'curve_recent{sec}',False))
    f['amm_volume_acceleration'] = f.amm_45_60_volume/(f.amm_0_5_volume+f.amm_5_15_volume+1e-6)
    f['amm_net_acceleration'] = f.amm_45_60_net-(f.amm_0_5_net+f.amm_5_15_net)
    f['migration_pop'] = f.amm_first/f.curve_last
    w = a.groupby(['mint','wallet'],sort=False).agg(buy=('buy_sol','sum'),sell=('sell_sol','sum'),arrival=('ts_rel','min')).reset_index()
    return f, w

def snapshot_features(rows, root, cache_dir=None):
    started=time.time(); frames=[]; edges=[]
    if cache_dir: Path(cache_dir).mkdir(parents=True,exist_ok=True)
    days=sorted(rows.day.unique())
    for i,day in enumerate(days):
        fc=Path(cache_dir)/f'{day}_features.parquet' if cache_dir else None
        ec=Path(cache_dir)/f'{day}_edges.parquet' if cache_dir else None
        if fc and fc.exists() and ec.exists():
            f,w=pd.read_parquet(fc),pd.read_parquet(ec)
        else:
            f,w=one_day(root,day)
            if fc: f.to_parquet(fc);w.to_parquet(ec,index=False)
        frames.append(f);edges.append(w)
        if i%5==0 or i==len(days)-1: print('Features',i+1,'/',len(days),round(time.time()-started,1),'s',flush=True)
        gc.collect()
    f=pd.concat(frames); assert f.index.is_unique
    f=f.reindex(rows.mint)
    cre=pd.read_csv(Path(root)/'pumpfun_token_creation.csv').drop_duplicates('mint').set_index('mint').reindex(rows.mint)
    for col in ['bundle_size','bundled_buys','bundled_buys_count','dev_balance','gas_used','amount_of_instructions','amount_of_lookup_reads','direct_pf_invocation']:
        f[col]=pd.to_numeric(cre[col],errors='coerce')
    f['age_s']=rows.set_index('mint').mt-cre.created_ts
    for col in ['entry','pre_total','pre_failed']: f[col]=rows.set_index('mint')[col]
    f['failure_share']=f.pre_failed/(f.pre_failed+f.pre_total)
    f['entry_to_reserve']=f.entry/f.amm_last
    f['hour_sin']=np.sin(2*np.pi*(rows.mt.to_numpy()%86400)/86400)
    f['hour_cos']=np.cos(2*np.pi*(rows.mt.to_numpy()%86400)/86400)
    # Absolute price levels removed except the organizer's explicit entry price.
    f=f.drop(columns=[c for c in f if c.endswith(('_first','_last','_high','_low')) and not c.endswith(('at_high','depth_last'))])
    return f.replace([np.inf,-np.inf],np.nan).astype('float32'),pd.concat(edges,ignore_index=True),cre.creator

def history_features(rows, edges, creators):
    """Freeze label histories before each day, mirroring unseen test-day inputs.

    Never update from the current day's labels. Each feature day is independently built
    from the previous 30 days and the strict two-hour embargo, including for train rows.
    """
    rows=rows.copy();rows['creator']=rows.mint.map(creators)
    bymint={m:g for m,g in edges.groupby('mint',sort=False)}
    output=[]
    for day in sorted(rows.day.unique()):
        start=pd.Timestamp(day,tz='UTC').timestamp()
        prior=rows[(rows.mt<start-7200)&(rows.mt>=start-30*86400)&rows.max_x.notna()].copy()
        assert (prior.mt+3660<start).all()
        prior['hit3']=(prior.max_x>=3).astype(float)
        prior['hit5']=(prior.max_x>=5).astype(float)
        prior['hit10']=(prior.max_x>=10).astype(float)
        prior['held']=np.maximum(prior.finalx-1.3,-1)
        prior['logmax']=np.log1p(prior.max_x.clip(0,100))
        metrics=['hit3','hit5','hit10','held','logmax']
        # Smoothing priors estimated ONLY from the history available on this day.
        priors=prior[metrics].mean().fillna(0)
        e=edges[(edges.mint.isin(prior.mint))&(edges.buy>0)].merge(prior[['mint']+metrics],on='mint',validate='many_to_one')
        counts=e.groupby('wallet').size()
        means=e.groupby('wallet')[metrics].sum().add(priors*20).div(counts+20,axis=0)
        means['count']=counts
        cg=prior.groupby('creator')[metrics].sum().add(priors*10)
        cc=prior.groupby('creator').size()
        cm=cg.div(cc+10,axis=0)
        for r in rows[rows.day==day].itertuples():
            v={'mint':r.mint,'creator_count':cc.get(r.creator,0)}
            for metric in metrics: v['creator_'+metric]=cm[metric].get(r.creator,priors[metric])
            w=bymint.get(r.mint)
            if w is not None:
                scores=means.reindex(w.wallet)
                for metric in metrics: scores[metric]=scores[metric].fillna(priors[metric])
                scores['count']=scores['count'].fillna(0)
                buy=w.buy.to_numpy();sell=w.sell.to_numpy()
                for metric in metrics+['count']:
                    s=scores[metric].to_numpy();b=s[buy>0]
                    v['wallet_'+metric+'_mean']=np.mean(b) if len(b) else np.nan
                    v['wallet_'+metric+'_top3']=np.sort(b)[-3:].mean() if len(b) else np.nan
                    v['wallet_'+metric+'_buyweighted']=np.sum(s*buy)/max(buy.sum(),1e-6)
                    v['wallet_'+metric+'_sellweighted']=np.sum(s*sell)/max(sell.sum(),1e-6)
                    v['wallet_'+metric+'_net']=np.sum(s*(buy-sell))/max((buy+sell).sum(),1e-6)
                v['wallet_known_share']=float((scores['count'].to_numpy()>0).mean())
            recent=prior[prior.mt>=start-3*86400]
            v['regime_count3d']=len(recent)
            for metric in metrics: v['regime_'+metric]=recent[metric].mean()
            output.append(v)
    return pd.DataFrame(output).set_index('mint').reindex(rows.mint).astype('float32')

def feature_columns(x, group):
    history=lambda c:c.startswith(('wallet_','creator_','regime_'))
    if group=='base': return BASE
    if group=='launch': return [c for c in x if not history(c) and not c.startswith(('curve_','amm_')) and c not in ['migration_pop','entry_to_reserve']]
    if group=='snapshot':return [c for c in x if not history(c)]
    if group=='all':return list(x.columns)
    if group=='no_wallet': return [c for c in x if not c.startswith('wallet_')]
    if group=='no_creator': return [c for c in x if not c.startswith('creator_')]
    if group=='no_regime': return [c for c in x if not c.startswith('regime_')]
    if group=='no_shape': return [c for c in x if not any(c.startswith('amm_'+str(s)+'_') for s in [0,5,15,30,45])]
    raise ValueError(group)

def fit_predict(x,y,z,config):
    if config.get('seeds'):
        members=np.asarray([fit_predict(x,y,z,{k:v for k,v in dict(config,seed=s).items() if k!='seeds'}) for s in config['seeds']])
        return members.mean(axis=0)-config.get('uncertainty_penalty',0.)*members.std(axis=0)
    cols=feature_columns(x,config['features']);x=x[cols];z=z[cols]
    params=dict(n_estimators=config.get('trees',220),learning_rate=.035,num_leaves=config.get('leaves',15),
                min_child_samples=100,reg_lambda=20,colsample_bytree=.8,subsample=.85,subsample_freq=1,
                random_state=config.get('seed',42),n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)
    family=config['family'];pred=[]
    levels=np.asarray(config.get('levels',LEVELS),float)
    if family=='extra_utility':
        from sklearn.ensemble import ExtraTreesRegressor
        target=np.column_stack([payoff(np.full(len(y),t),y.max_x,y.finalx) for t in levels])
        m=ExtraTreesRegressor(n_estimators=180,max_depth=10,min_samples_leaf=80,max_features=.8,n_jobs=4,random_state=config.get('seed',42))
        m.fit(x.fillna(-999),target)
        return m.predict(z.fillna(-999))
    if family=='baseline':
        model=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=15,min_child_samples=50,verbosity=-1,n_jobs=4)
        return model.fit(x,(y.max_x>=5).astype(int)).predict_proba(z)[:,1,None]
    if family=='cat_utility':
        from catboost import CatBoostRegressor
        target=np.column_stack([payoff(np.full(len(y),t),y.max_x,y.finalx) for t in levels])
        m=CatBoostRegressor(iterations=config.get('trees',300),depth=5,learning_rate=.04,loss_function='MultiRMSE',l2_leaf_reg=20,thread_count=4,random_seed=config.get('seed',42),verbose=False,allow_writing_files=False)
        m.fit(x.fillna(-999),target)
        return m.predict(z.fillna(-999))
    for t in levels:
        if family=='binary':
            target=(y.max_x>=t).astype(int)
            if target.nunique()<2:p=np.full(len(z),float(target.mean()))
            else:p=lgb.LGBMClassifier(**params).fit(x,target).predict_proba(z)[:,1]
        elif family=='logistic':
            from sklearn.pipeline import make_pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            from sklearn.linear_model import LogisticRegression
            target=(y.max_x>=t).astype(int)
            xx=np.sign(x)*np.log1p(np.abs(x));zz=np.sign(z)*np.log1p(np.abs(z))
            m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(C=.05,max_iter=500))
            p=m.fit(xx,target).predict_proba(zz)[:,1]
        elif family in ['utility','poisson']:
            target=payoff(np.full(len(y),t),y.max_x,y.finalx)
            kw={'objective':'poisson'} if family=='poisson' else {}
            m=lgb.LGBMRegressor(**params,**kw).fit(x,target+(family=='poisson'))
            p=m.predict(z)-(family=='poisson')
        else:raise ValueError(family)
        pred.append(p)
    result=np.column_stack(pred)
    if family in ['binary','logistic']:result=np.minimum.accumulate(result,axis=1)
    return result

def decide(pred, family, margin=0., levels=LEVELS):
    levels=np.asarray(levels,float)
    # Binary uses worst-case miss=-1: a conservative EV bound, NOT a fitted miss mean.
    ev=pred*(levels-.3)-1 if family in ['binary','logistic'] else pred
    j=ev.argmax(axis=1);best=ev[np.arange(len(ev)),j]
    return np.where(best>margin,levels[j],0.)

def summarize(rows,tp):
    s=payoff(tp,rows.max_x,rows.finalx);taken=tp>0;hit=taken&(rows.max_x.to_numpy()>=tp)
    return dict(trades=int(taken.sum()),wins=int((s>0).sum()),losses=int((s<0).sum()),hits=int(hit.sum()),
                pnl=float(s.sum()),pnl_per_trade=float(s.sum()/max(taken.sum(),1)),
                held_pnl=float(s[taken&~hit].sum()),tp_distribution=str(dict(zip(*np.unique(tp[taken],return_counts=True)))))

def validate_submission(sub,sample):
    assert list(sub.columns)==['mint','tp']
    assert len(sub)==len(sample) and sub.mint.is_unique and set(sub.mint)==set(sample.mint)
    payoff(sub.tp,np.zeros(len(sub)),np.zeros(len(sub)))

"""Adapted from kozykappa's public Pump.fun reference.
https://www.kaggle.com/code/kozykappa/pump-fun-prediction-with-lb-score-6-67892
History availability uses the strict daily two-hour gap. No daily top-K code is included.
"""
import os
import re
import gc
import math
import warnings
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

SEED = 20260930
N_JOBS = 4
WSOL = "So11111111111111111111111111111111111111112"
TP_GRID = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0], dtype=np.float32)
OOF_DAYS = 7
TOP_WALLETS = 25


def find_root():
    roots = []
    for base in [Path("/kaggle/input"), Path("/mnt/data"), Path(".")]:
        if not base.exists():
            continue
        for p in base.rglob("train.csv"):
            r = p.parent
            if (r / "pumpfun_token_creation.csv").exists() and (r / "pfamm_migrations.csv").exists():
                roots.append(r)
        for p in base.rglob("train (3).csv"):
            r = p.parent
            if (r / "pumpfun_token_creation.csv").exists() and (r / "pfamm_migrations.csv").exists():
                roots.append(r)
    if not roots:
        raise FileNotFoundError("Could not locate competition data root")
    roots = sorted(set(roots), key=lambda x: (0 if str(x).startswith("/kaggle/input") else 1, len(str(x))))
    return roots[0]


def pick_csv(root, names):
    for n in names:
        p = root / n
        if p.exists():
            return p
    for n in names:
        hits = list(root.rglob(n))
        if hits:
            return hits[0]
    raise FileNotFoundError(names)


def parquet_map(root, key):
    out = {}
    for p in root.rglob(f"*{key}*.parquet"):
        s = str(p)
        m = re.search(r"day[=_-](\d{4}-\d{2}-\d{2})", s)
        if m:
            out[m.group(1)] = p
    return out


def parquet_read(path, cols):
    try:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(str(path)).schema.names)
        use = [c for c in cols if c in avail]
        return pd.read_parquet(path, columns=use)
    except Exception:
        d = pd.read_parquet(path)
        return d[[c for c in cols if c in d.columns]]


def num(s, default=0.0):
    return pd.to_numeric(s, errors="coerce").fillna(default)


def safe_div(a, b, eps=1e-9):
    return a / (b + eps)


def wallet_concentration(d, wallet_col, prefix, weight_col="sol"):
    if d.empty or wallet_col not in d.columns:
        return pd.DataFrame(columns=["mint"])
    q = d[["mint", wallet_col, weight_col]].copy()
    q = q[q[wallet_col].notna()]
    if q.empty:
        return pd.DataFrame(columns=["mint"])
    q[weight_col] = num(q[weight_col])
    q = q.groupby(["mint", wallet_col], observed=True, sort=False)[weight_col].sum().reset_index()
    q = q.sort_values(["mint", weight_col], ascending=[True, False])
    q["rk"] = q.groupby("mint", sort=False).cumcount()
    g = q.groupby("mint", sort=False)[weight_col]
    total = g.sum().rename(f"{prefix}_wallet_vol")
    top1 = g.max().rename(f"{prefix}_wallet_top1")
    top3 = q[q.rk < 3].groupby("mint", sort=False)[weight_col].sum().rename(f"{prefix}_wallet_top3")
    sq = q.assign(_sq=q[weight_col] ** 2).groupby("mint", sort=False)["_sq"].sum().rename("_sq")
    out = pd.concat([total, top1, top3, sq], axis=1).reset_index()
    out[f"{prefix}_top1_share"] = safe_div(out[f"{prefix}_wallet_top1"], out[f"{prefix}_wallet_vol"])
    out[f"{prefix}_top3_share"] = safe_div(out[f"{prefix}_wallet_top3"], out[f"{prefix}_wallet_vol"])
    out[f"{prefix}_hhi"] = safe_div(out["_sq"], out[f"{prefix}_wallet_vol"] ** 2)
    return out.drop(columns=["_sq"])


def slot_features(d, prefix):
    if d.empty or "slot" not in d.columns:
        return pd.DataFrame(columns=["mint"])
    z = d.groupby(["mint", "slot"], sort=False).size().rename("n").reset_index()
    z["clustered"] = np.where(z.n > 1, z.n, 0)
    out = z.groupby("mint", sort=False).agg(
        **{f"{prefix}_slot_max": ("n", "max"), f"{prefix}_slot_clusters": ("clustered", lambda s: int((s > 0).sum())), f"{prefix}_clustered_trades": ("clustered", "sum"), f"{prefix}_slot_n": ("slot", "size")}
    ).reset_index()
    return out


def curve_features(d):
    if d is None or d.empty:
        return pd.DataFrame(columns=["mint"]), pd.DataFrame(columns=["mint", "wallet"])
    d = d.copy()
    for c in ["ts_rel", "failed", "sol", "tok", "new_price", "provided_gas_fee", "fee", "consumed_gas", "min_amount_out", "max_amount_in", "holder_rewards"]:
        if c not in d.columns:
            d[c] = 0
        d[c] = num(d[c])
    if "wallet" not in d.columns:
        d["wallet"] = d.get("signing_wallet", "")
    d["wallet"] = d["wallet"].fillna("").astype(str)
    d["direction"] = d.get("direction", "").fillna("").astype(str).str.lower()
    d["_buy"] = d.direction.eq("buy")
    e = d[(d.failed == 0) & (d.ts_rel <= 0)].copy()
    f = d[(d.failed != 0) & (d.ts_rel <= 60)].copy()
    outs = []
    wallets = pd.DataFrame(columns=["mint", "wallet"])
    if not e.empty:
        e = e.sort_values(["mint", "ts_rel", "slot" if "slot" in e.columns else "mint"])
        e["_buy_sol"] = e.sol * e._buy
        e["_sell_sol"] = e.sol * (~e._buy)
        e["_late600_sol"] = e.sol * (e.ts_rel >= -600)
        e["_late120_sol"] = e.sol * (e.ts_rel >= -120)
        e["_late30_sol"] = e.sol * (e.ts_rel >= -30)
        e["_late600_n"] = (e.ts_rel >= -600).astype(np.int16)
        e["_late120_n"] = (e.ts_rel >= -120).astype(np.int16)
        e["_late30_n"] = (e.ts_rel >= -30).astype(np.int16)
        e["_fee_mismatch"] = (e.get("signing_wallet", e.wallet).fillna("").astype(str) != e.get("fee_payer", e.wallet).fillna("").astype(str)).astype(np.int8)
        g = e.groupby("mint", sort=False)
        out = g.agg(
            c_n=("mint", "size"), c_wallets=("wallet", "nunique"), c_sol=("sol", "sum"), c_sol_max=("sol", "max"), c_sol_med=("sol", "median"),
            c_tok=("tok", "sum"), c_buy_n=("_buy", "sum"), c_buy_sol=("_buy_sol", "sum"), c_buy_sol_max=("_buy_sol", "max"), c_sell_sol=("_sell_sol", "sum"),
            c_ts_first=("ts_rel", "min"), c_ts_last=("ts_rel", "max"), c_price_first=("new_price", "first"), c_price_last=("new_price", "last"),
            c_price_min=("new_price", "min"), c_price_max=("new_price", "max"), c_late600_sol=("_late600_sol", "sum"), c_late120_sol=("_late120_sol", "sum"),
            c_late30_sol=("_late30_sol", "sum"), c_late600_n=("_late600_n", "sum"), c_late120_n=("_late120_n", "sum"), c_late30_n=("_late30_n", "sum"),
            c_gas_mean=("provided_gas_fee", "mean"), c_fee_mean=("fee", "mean"), c_cu_mean=("consumed_gas", "mean"), c_holder_rewards=("holder_rewards", "sum"),
            c_fee_mismatch=("_fee_mismatch", "mean")
        ).reset_index()
        out["c_sell_n"] = out.c_n - out.c_buy_n
        out["c_buy_share"] = safe_div(out.c_buy_sol, out.c_sol)
        out["c_net_buy_share"] = safe_div(out.c_buy_sol - out.c_sell_sol, out.c_sol)
        out["c_duration"] = (-out.c_ts_first).clip(lower=0)
        out["c_late600_vol_share"] = safe_div(out.c_late600_sol, out.c_sol)
        out["c_late120_vol_share"] = safe_div(out.c_late120_sol, out.c_sol)
        out["c_late30_vol_share"] = safe_div(out.c_late30_sol, out.c_sol)
        out["c_late600_n_share"] = safe_div(out.c_late600_n, out.c_n)
        out["c_late120_n_share"] = safe_div(out.c_late120_n, out.c_n)
        out["c_late30_n_share"] = safe_div(out.c_late30_n, out.c_n)
        out["c_price_ret"] = safe_div(out.c_price_last, out.c_price_first) - 1
        out["c_peak_drawdown"] = safe_div(out.c_price_last, out.c_price_max) - 1
        out["c_price_range"] = safe_div(out.c_price_max, out.c_price_min) - 1
        out["c_price_position"] = safe_div(out.c_price_last - out.c_price_min, out.c_price_max - out.c_price_min)
        outs.append(out)
        wc = wallet_concentration(e, "wallet", "c")
        outs.append(wc)
        sf = slot_features(e, "c")
        outs.append(sf)
        w = e.groupby(["mint", "wallet"], sort=False).agg(n=("mint", "size"), buys=("_buy", "sum"), sol=("sol", "sum")).reset_index()
        w["sells"] = w.n - w.buys
        rt = w.assign(rt=((w.buys > 0) & (w.sells > 0)).astype(np.int8)).groupby("mint", sort=False).agg(c_roundtrip_wallets=("rt", "sum")).reset_index()
        outs.append(rt)
        wallets = w[["mint", "wallet"]].drop_duplicates()
    if not f.empty:
        f["_buy"] = f.direction.eq("buy")
        f["_recent60"] = (f.ts_rel >= -60).astype(np.int8)
        f["_recent600"] = (f.ts_rel >= -600).astype(np.int8)
        fg = f.groupby("mint", sort=False).agg(
            cf_n=("mint", "size"), cf_wallets=("wallet", "nunique"), cf_buy_n=("_buy", "sum"), cf_recent60=("_recent60", "sum"), cf_recent600=("_recent600", "sum"),
            cf_gas_mean=("provided_gas_fee", "mean"), cf_gas_max=("provided_gas_fee", "max"), cf_fee_mean=("fee", "mean"), cf_cu_mean=("consumed_gas", "mean"),
            cf_minout_nonzero=("min_amount_out", lambda s: float((s > 0).mean())), cf_maxin_nonzero=("max_amount_in", lambda s: float((s > 0).mean()))
        ).reset_index()
        fg["cf_buy_share"] = safe_div(fg.cf_buy_n, fg.cf_n)
        fg["cf_recent60_share"] = safe_div(fg.cf_recent60, fg.cf_n)
        fg["cf_recent600_share"] = safe_div(fg.cf_recent600, fg.cf_n)
        outs.append(fg)
    if not outs:
        return pd.DataFrame(columns=["mint"]), wallets
    out = outs[0]
    for z in outs[1:]:
        out = out.merge(z, on="mint", how="outer")
    return out, wallets


def amm_features(d):
    if d is None or d.empty:
        return pd.DataFrame(columns=["mint"]), pd.DataFrame(columns=["mint", "wallet"]), pd.DataFrame(columns=["mint", "wallet", "cur_sol"])
    d = d.copy()
    for c in ["ts_rel", "sol", "tok", "new_price", "provided_gas_fee", "fee", "consumed_gas", "pool_base_token_reserves_after", "pool_quote_token_reserves_after", "lp_fee", "protocol_fee", "coin_creator_fees", "can_boost", "is_exact_quote"]:
        if c not in d.columns:
            d[c] = 0
        d[c] = num(d[c])
    d = d[(d.ts_rel >= 0) & (d.ts_rel <= 60)].copy()
    if d.empty:
        return pd.DataFrame(columns=["mint"]), pd.DataFrame(columns=["mint", "wallet"]), pd.DataFrame(columns=["mint", "wallet", "cur_sol"])
    d["direction"] = d.get("direction", "").fillna("").astype(str).str.upper()
    d["base_token"] = d.get("base_token", "").fillna("").astype(str)
    raw_b = d.direction.str.startswith("B")
    d["_buy"] = np.where(d.base_token.eq(WSOL), ~raw_b, raw_b)
    d["wallet"] = d.get("signing_wallet", "").fillna("").astype(str)
    d["_buy_sol"] = d.sol * d._buy
    d["_sell_sol"] = d.sol * (~d._buy)
    d["_fee_mismatch"] = (d.wallet != d.get("fee_payer", d.wallet).fillna("").astype(str)).astype(np.int8)
    d["_creator_trade"] = (d.wallet == d.get("coin_creator", "").fillna("").astype(str)).astype(np.int8)
    d["_creator_buy_sol"] = d.sol * d._creator_trade * d._buy
    d["_creator_sell_sol"] = d.sol * d._creator_trade * (~d._buy)
    d["_sol_depth"] = np.where(d.base_token.eq(WSOL), d.pool_base_token_reserves_after, d.pool_quote_token_reserves_after) / 1e9
    d = d.sort_values(["mint", "ts_rel", "slot" if "slot" in d.columns else "mint"])
    for i, (lo, hi) in enumerate([(0, 15), (15, 30), (30, 45), (45, 61)]):
        m = (d.ts_rel >= lo) & (d.ts_rel < hi)
        d[f"_w{i}_n"] = m.astype(np.int8)
        d[f"_w{i}_sol"] = d.sol * m
        d[f"_w{i}_buy_sol"] = d.sol * m * d._buy
    g = d.groupby("mint", sort=False)
    out = g.agg(
        a_n=("mint", "size"), a_wallets=("wallet", "nunique"), a_sol=("sol", "sum"), a_sol_max=("sol", "max"), a_sol_med=("sol", "median"), a_tok=("tok", "sum"),
        a_buy_n=("_buy", "sum"), a_buy_sol=("_buy_sol", "sum"), a_buy_sol_max=("_buy_sol", "max"), a_sell_sol=("_sell_sol", "sum"), a_price_first=("new_price", "first"), a_price_last=("new_price", "last"),
        a_price_min=("new_price", "min"), a_price_max=("new_price", "max"), a_depth_first=("_sol_depth", "first"), a_depth_last=("_sol_depth", "last"),
        a_depth_min=("_sol_depth", "min"), a_depth_max=("_sol_depth", "max"), a_fee_mismatch=("_fee_mismatch", "mean"), a_exact_quote=("is_exact_quote", "mean"),
        a_gas_mean=("provided_gas_fee", "mean"), a_gas_max=("provided_gas_fee", "max"), a_fee_mean=("fee", "mean"), a_cu_mean=("consumed_gas", "mean"),
        a_lp_fee=("lp_fee", "sum"), a_protocol_fee=("protocol_fee", "sum"), a_creator_fees=("coin_creator_fees", "sum"), a_creator_trade_share=("_creator_trade", "mean"),
        a_creator_buy_sol=("_creator_buy_sol", "sum"), a_creator_sell_sol=("_creator_sell_sol", "sum"), a_can_boost=("can_boost", "max"),
        **{f"a_w{i}_n": (f"_w{i}_n", "sum") for i in range(4)},
        **{f"a_w{i}_sol": (f"_w{i}_sol", "sum") for i in range(4)},
        **{f"a_w{i}_buy_sol": (f"_w{i}_buy_sol", "sum") for i in range(4)}
    ).reset_index()
    out["a_sell_n"] = out.a_n - out.a_buy_n
    out["a_buy_share"] = safe_div(out.a_buy_sol, out.a_sol)
    out["a_net_buy_share"] = safe_div(out.a_buy_sol - out.a_sell_sol, out.a_sol)
    out["a_price_ret"] = safe_div(out.a_price_last, out.a_price_first) - 1
    out["a_peak_drawdown"] = safe_div(out.a_price_last, out.a_price_max) - 1
    out["a_price_range"] = safe_div(out.a_price_max, out.a_price_min) - 1
    out["a_price_position"] = safe_div(out.a_price_last - out.a_price_min, out.a_price_max - out.a_price_min)
    out["a_depth_ret"] = safe_div(out.a_depth_last, out.a_depth_first) - 1
    out["a_depth_range"] = safe_div(out.a_depth_max - out.a_depth_min, out.a_depth_first)
    out["a_flow_accel"] = safe_div(out.a_w2_sol + out.a_w3_sol, out.a_w0_sol + out.a_w1_sol) - 1
    out["a_late_early"] = safe_div(out.a_w3_sol, out.a_w0_sol) - 1
    out["a_buy_pressure_early"] = safe_div(out.a_w0_buy_sol + out.a_w1_buy_sol, out.a_w0_sol + out.a_w1_sol)
    out["a_buy_pressure_late"] = safe_div(out.a_w2_buy_sol + out.a_w3_buy_sol, out.a_w2_sol + out.a_w3_sol)
    out["a_buy_pressure_delta"] = out.a_buy_pressure_late - out.a_buy_pressure_early
    out["a_buy_pressure_0_15"] = safe_div(out.a_w0_buy_sol, out.a_w0_sol)
    out["a_buy_pressure_45_60"] = safe_div(out.a_w3_buy_sol, out.a_w3_sol)
    wc = wallet_concentration(d, "wallet", "a")
    sf = slot_features(d, "a")
    w = d.groupby(["mint", "wallet"], sort=False).agg(n=("mint", "size"), buys=("_buy", "sum"), sol=("sol", "sum")).reset_index()
    w["sells"] = w.n - w.buys
    rt = w.assign(rt=((w.buys > 0) & (w.sells > 0)).astype(np.int8)).groupby("mint", sort=False).agg(a_roundtrip_wallets=("rt", "sum")).reset_index()
    out = out.merge(wc, on="mint", how="left").merge(sf, on="mint", how="left").merge(rt, on="mint", how="left")
    buyers = d[d._buy & d.wallet.ne("")].groupby(["mint", "wallet"], sort=False)["sol"].sum().reset_index(name="cur_sol")
    buyers = buyers.sort_values(["mint", "cur_sol"], ascending=[True, False])
    buyers = buyers[buyers.groupby("mint", sort=False).cumcount() < TOP_WALLETS].copy()
    wallets = w[["mint", "wallet"]].drop_duplicates()
    return out, wallets, buyers


def extract_tape_features(root, base):
    c_map = parquet_map(root, "pumpfun_all_swaps")
    a_map = parquet_map(root, "pumpswap_all_swaps")
    days = sorted(base.day.astype(str).unique())
    ccols = ["mint", "ts_rel", "direction", "failed", "sol", "tok", "new_price", "wallet", "signing_wallet", "fee_payer", "slot", "provided_gas_fee", "fee", "consumed_gas", "min_amount_out", "max_amount_in", "holder_rewards"]
    acols = ["mint", "ts_rel", "direction", "base_token", "sol", "tok", "new_price", "signing_wallet", "fee_payer", "slot", "provided_gas_fee", "fee", "consumed_gas", "pool_base_token_reserves_after", "pool_quote_token_reserves_after", "is_exact_quote", "coin_creator", "can_boost", "lp_fee", "protocol_fee", "coin_creator_fees"]
    feats = []
    exps = []
    for day in days:
        mints = set(base.loc[base.day.astype(str).eq(day), "mint"].astype(str))
        cf = pd.DataFrame(columns=["mint"])
        af = pd.DataFrame(columns=["mint"])
        cw = pd.DataFrame(columns=["mint", "wallet"])
        aw = pd.DataFrame(columns=["mint", "wallet"])
        exp = pd.DataFrame(columns=["mint", "wallet", "cur_sol"])
        if day in c_map:
            c = parquet_read(c_map[day], ccols)
            if "mint" in c:
                c = c[c.mint.astype(str).isin(mints)]
            cf, cw = curve_features(c)
            del c
        if day in a_map:
            a = parquet_read(a_map[day], acols)
            if "mint" in a:
                a = a[a.mint.astype(str).isin(mints)]
            af, aw, exp = amm_features(a)
            del a
        z = pd.DataFrame({"mint": list(mints)})
        if not cf.empty:
            z = z.merge(cf, on="mint", how="left")
        if not af.empty:
            z = z.merge(af, on="mint", how="left")
        if not cw.empty and not aw.empty:
            ov = cw.merge(aw, on=["mint", "wallet"], how="inner").groupby("mint", sort=False).size().rename("cross_wallet_overlap_n").reset_index()
            z = z.merge(ov, on="mint", how="left")
        if "cross_wallet_overlap_n" not in z:
            z["cross_wallet_overlap_n"] = 0
        if "a_wallets" in z:
            z["cross_wallet_overlap_amm_share"] = safe_div(z.cross_wallet_overlap_n.fillna(0), z.a_wallets.fillna(0))
        if "c_wallets" in z:
            z["cross_wallet_overlap_curve_share"] = safe_div(z.cross_wallet_overlap_n.fillna(0), z.c_wallets.fillna(0))
        feats.append(z)
        if not exp.empty:
            exps.append(exp)
        print(f"tape {day}: curve={day in c_map} amm={day in a_map} tokens={len(mints)}")
        gc.collect()
    f = pd.concat(feats, ignore_index=True) if feats else pd.DataFrame({"mint": base.mint})
    e = pd.concat(exps, ignore_index=True) if exps else pd.DataFrame(columns=["mint", "wallet", "cur_sol"])
    return f.drop_duplicates("mint"), e


def launch_features(base, creation, migrations):
    ccols = ["mint", "created_ts", "creator", "name", "symbol", "url", "bundle_size", "gas_used", "amount_of_instructions", "amount_of_lookup_reads", "amount_of_lookup_writes", "bundle_structure", "bundled_buys", "bundled_buys_count", "dev_balance", "creation_ix_index", "pf_program_index", "direct_pf_invocation", "mayhem_mode", "token_program", "is_cashback_enabled"]
    c = creation[[x for x in ccols if x in creation.columns]].drop_duplicates("mint").copy()
    cr_hist = c[["mint", "creator", "created_ts"]].copy()
    cr_hist["created_ts"] = num(cr_hist.created_ts)
    cr_hist = cr_hist.sort_values(["creator", "created_ts", "mint"])
    cr_hist["creator_prev_launches"] = cr_hist.groupby("creator", sort=False).cumcount()
    cr_hist["creator_prev_created_ts"] = cr_hist.groupby("creator", sort=False)["created_ts"].shift()
    cr_hist["creator_prev_gap"] = cr_hist.created_ts - cr_hist.creator_prev_created_ts
    c = c.merge(cr_hist[["mint", "creator_prev_launches", "creator_prev_gap"]], on="mint", how="left")
    mcols = ["mint", "mt", "user", "mint_amount", "sol_amount", "pool_migration_fee", "tx_idx"]
    m = migrations[[x for x in mcols if x in migrations.columns]].copy()
    if "mt" in m.columns:
        m = m.sort_values(["mint", "mt"]).drop_duplicates(["mint", "mt"], keep="last")
        x = base.merge(c, on="mint", how="left").merge(m, on=["mint", "mt"], how="left", suffixes=("", "_mig"))
    else:
        x = base.merge(c, on="mint", how="left").merge(m.drop_duplicates("mint"), on="mint", how="left", suffixes=("", "_mig"))
    out = x[["mint", "mt", "day", "pre_total", "pre_failed", "entry", "_is_train"] + [c for c in ["finalx", "max_x"] if c in x.columns]].copy()
    out["fail_ratio"] = safe_div(num(x.pre_failed), num(x.pre_total) + num(x.pre_failed))
    out["log_pre_total"] = np.log1p(num(x.pre_total).clip(lower=0))
    out["log_pre_failed"] = np.log1p(num(x.pre_failed).clip(lower=0))
    out["log_entry"] = np.log(np.clip(num(x.entry, np.nan), 1e-18, None))
    created = num(x.get("created_ts", 0))
    age = (num(x.mt) - created).clip(lower=0)
    out["age_sec"] = age
    out["log_age_sec"] = np.log1p(age)
    for col in ["bundle_size", "gas_used", "amount_of_instructions", "amount_of_lookup_reads", "amount_of_lookup_writes", "bundled_buys", "bundled_buys_count", "dev_balance", "creation_ix_index", "pf_program_index", "direct_pf_invocation", "mayhem_mode", "is_cashback_enabled", "creator_prev_launches", "creator_prev_gap"]:
        if col in x:
            out[col] = num(x[col], np.nan)
    bb = num(x.get("bundled_buys", 0))
    bc = num(x.get("bundled_buys_count", 0))
    db = num(x.get("dev_balance", 0))
    out["bundled_share_supply"] = bb / 1e15
    out["dev_share_supply"] = db / 1e15
    out["bundle_buy_per_count"] = safe_div(bb, bc)
    out["dev_vs_bundle"] = safe_div(db, bb)
    if "sol_amount" in x:
        out["migration_sol"] = num(x.sol_amount) / 1e9
        out["log_migration_sol"] = np.log1p(out.migration_sol.clip(lower=0))
    if "mint_amount" in x:
        out["migration_token"] = num(x.mint_amount) / 1e6
    if "pool_migration_fee" in x:
        out["migration_fee_sol"] = num(x.pool_migration_fee) / 1e9
    if "tx_idx" in x:
        out["migration_tx_idx"] = num(x.tx_idx, np.nan)
    out["creator_is_migrator"] = (x.get("creator", "").fillna("").astype(str) == x.get("user", "").fillna("").astype(str)).astype(np.int8)
    dt = pd.to_datetime(x.mt, unit="s", utc=True)
    out["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)
    for col in ["name", "symbol"]:
        if col in x:
            s = x[col].fillna("").astype(str)
            out[f"{col}_len"] = s.str.len()
            out[f"{col}_digits"] = s.str.count(r"\d")
            out[f"{col}_upper"] = s.str.count(r"[A-Z]")
            out[f"{col}_nonascii"] = s.map(lambda z: sum(ord(ch) > 127 for ch in z))
            out[f"{col}_spaces"] = s.str.count(r"\s")
            out[f"{col}_uniq_ratio"] = s.map(lambda z: len(set(z)) / max(len(z), 1))
    if "name" in x and "symbol" in x:
        out["name_symbol_same"] = (x.name.fillna("").astype(str).str.lower().str.replace("$", "", regex=False) == x.symbol.fillna("").astype(str).str.lower().str.replace("$", "", regex=False)).astype(np.int8)
    if "url" in x:
        s = x.url.fillna("").astype(str).str.lower()
        out["url_len"] = s.str.len()
        out["url_ipfs"] = s.str.contains("ipfs", regex=False).astype(np.int8)
        out["url_json"] = s.str.contains("json", regex=False).astype(np.int8)
        out["url_http"] = s.str.startswith("http").astype(np.int8)
    if "bundle_structure" in x:
        s = x.bundle_structure.fillna("").astype(str)
        out["bundle_struct_len"] = s.str.len()
        out["bundle_B_ops"] = s.str.count(r"\d+B")
        out["bundle_T_ops"] = s.str.count(r"\d+T:")
        out["bundle_ATA_ops"] = s.str.count("ATA")
        out["bundle_GL_ops"] = s.str.count("GL:")
    if "token_program" in x:
        out["token2022"] = x.token_program.fillna("").astype(str).str.startswith("TokenzQ").astype(np.int8)
    out["creator"] = x.get("creator", "").fillna("").astype(str)
    return out



def add_cross_microstructure(x):
    out = x.copy()
    def ratio(name, a, b):
        if a in out.columns and b in out.columns:
            out[name] = safe_div(pd.to_numeric(out[a], errors="coerce"), pd.to_numeric(out[b], errors="coerce"))
    ratio("raw_fail_share", "cf_n", "c_n")
    if "cf_n" in out.columns and "c_n" in out.columns:
        out["raw_fail_share"] = safe_div(out.cf_n.fillna(0), out.cf_n.fillna(0) + out.c_n.fillna(0))
    ratio("amm_curve_trade_ratio", "a_n", "c_n")
    ratio("amm_curve_wallet_ratio", "a_wallets", "c_wallets")
    ratio("amm_curve_sol_ratio", "a_sol", "c_sol")
    ratio("amm_turnover_depth", "a_sol", "a_depth_first")
    ratio("amm_buy_depth", "a_buy_sol", "a_depth_first")
    ratio("amm_max_buy_depth", "a_buy_sol_max", "a_depth_first")
    ratio("amm_late_depth", "a_w3_sol", "a_depth_last")
    ratio("creator_sell_depth", "a_creator_sell_sol", "a_depth_last")
    if "a_buy_pressure_late" in out.columns and "a_top1_share" in out.columns and "a_w3_sol" in out.columns:
        out["organic_late_flow"] = out.a_buy_pressure_late.fillna(0) * (1 - out.a_top1_share.fillna(1).clip(0, 1)) * np.log1p(out.a_w3_sol.fillna(0).clip(lower=0))
    if "dev_share_supply" in out.columns and "bundled_share_supply" in out.columns:
        out["insider_overhang"] = out.dev_share_supply.fillna(0) + out.bundled_share_supply.fillna(0)
    if "a_depth_last" in out.columns and "migration_sol" in out.columns:
        out["depth_vs_migration"] = safe_div(out.a_depth_last, out.migration_sol)
    return out

def add_market_history(x):
    out = x.copy()
    times_all = np.sort(out.mt.values.astype(np.int64))
    for sec, nm in [(900, "15m"), (3600, "1h"), (21600, "6h"), (86400, "24h")]:
        vals = np.empty(len(out), dtype=np.float32)
        for idx, t in enumerate(out.mt.values.astype(np.int64)):
            r = np.searchsorted(times_all, t, side="left")
            l = np.searchsorted(times_all, t - sec, side="left")
            vals[idx] = r - l
        out[f"activity_{nm}"] = vals
    tr = out[out._is_train.eq(1) & out.max_x.notna() & out.finalx.notna()].sort_values("mt")
    tt = tr.mt.values.astype(np.int64)
    y3 = (tr.max_x.values >= 3).astype(np.float64)
    y5 = (tr.max_x.values >= 5).astype(np.float64)
    y10 = (tr.max_x.values >= 10).astype(np.float64)
    pay = np.maximum(tr.finalx.values.astype(np.float64) - 1.3, -1)
    lmx = np.log1p(np.clip(tr.max_x.values.astype(np.float64), 0, 100))
    def cs(a):
        return np.r_[0.0, np.cumsum(a)]
    c3, c5, c10, cp, cm = map(cs, [y3, y5, y10, pay, lmx])
    day_start = pd.to_datetime(out.day.astype(str), utc=True, errors="coerce").astype("int64").values // 10**9
    for sec, nm in [(21600, "6h"), (86400, "24h"), (259200, "3d")]:
        n_arr = np.zeros(len(out), dtype=np.float32)
        r3 = np.zeros(len(out), dtype=np.float32)
        r5 = np.zeros(len(out), dtype=np.float32)
        r10 = np.zeros(len(out), dtype=np.float32)
        fp = np.zeros(len(out), dtype=np.float32)
        lm = np.zeros(len(out), dtype=np.float32)
        for i, t in enumerate(out.mt.values.astype(np.int64)):
            cutoff = int(day_start[i]) - 7201
            r = np.searchsorted(tt, cutoff, side="right")
            l = np.searchsorted(tt, cutoff - sec, side="left")
            n = r - l
            n_arr[i] = n
            if n:
                r3[i] = (c3[r] - c3[l]) / n
                r5[i] = (c5[r] - c5[l]) / n
                r10[i] = (c10[r] - c10[l]) / n
                fp[i] = (cp[r] - cp[l]) / n
                lm[i] = (cm[r] - cm[l]) / n
        out[f"mkt_{nm}_n"] = n_arr
        out[f"mkt_{nm}_r3"] = r3
        out[f"mkt_{nm}_r5"] = r5
        out[f"mkt_{nm}_r10"] = r10
        out[f"mkt_{nm}_heldpay"] = fp
        out[f"mkt_{nm}_logmax"] = lm
    return out

def add_unlabeled_regime(x, cols):
    out = x.copy()
    s = out.sort_values("mt").copy()
    t = s.mt.values.astype(np.int64)
    orig = s.index.values
    for c in cols:
        if c not in s.columns:
            continue
        v = pd.to_numeric(s[c], errors="coerce").values.astype(np.float64)
        ok = np.isfinite(v).astype(np.float64)
        vv = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        cv = np.r_[0.0, np.cumsum(vv * ok)]
        cn = np.r_[0.0, np.cumsum(ok)]
        for sec, nm in [(3600, "1h"), (21600, "6h")]:
            z = np.full(len(s), np.nan, dtype=np.float32)
            for i, ti in enumerate(t):
                r = np.searchsorted(t, ti, side="left")
                l = np.searchsorted(t, ti - sec, side="left")
                n = cn[r] - cn[l]
                if n > 0:
                    z[i] = (cv[r] - cv[l]) / n
            out.loc[orig, f"reg_{nm}_{c}"] = z
    return out


def add_identity_history(x, wallet_exp):
    out = x.copy()
    exp_map = {}
    if wallet_exp is not None and not wallet_exp.empty:
        for mint, z in wallet_exp.groupby("mint", sort=False):
            z = z.dropna(subset=["wallet"]).copy()
            z = z[z.wallet.astype(str).ne("")]
            if len(z):
                exp_map[str(mint)] = list(zip(z.wallet.astype(str).tolist(), num(z.cur_sol).tolist()))
    cstats = defaultdict(lambda: np.zeros(6, dtype=np.float64))
    wstats = defaultdict(lambda: np.zeros(6, dtype=np.float64))
    pending = deque()
    names = [
        "creator_hist_n", "creator_r3", "creator_r5", "creator_r10", "creator_logmax", "creator_heldpay",
        "wallet_current_n", "wallet_known_n", "wallet_known_share", "wallet_hist_n_wavg", "wallet_hist_n_max",
        "wallet_r3_wavg", "wallet_r5_wavg", "wallet_r10_wavg", "wallet_r5_best2", "wallet_logmax_wavg", "wallet_heldpay_wavg"
    ]
    vals = {n: np.zeros(len(out), dtype=np.float32) for n in names}
    day_groups = out.sort_values(["day", "mt"]).groupby("day", sort=True)
    for day, block in day_groups:
        day_start = int(pd.Timestamp(day, tz="UTC").timestamp())
        while pending and pending[0][0] <= day_start:
            _, creator, wallets, maxx, finalx = pending.popleft()
            arr = np.array([1.0, maxx >= 3, maxx >= 5, maxx >= 10, math.log1p(min(maxx, 100.0)), max(finalx - 1.3, -1.0)], dtype=np.float64)
            cstats[creator] += arr
            for w in wallets:
                wstats[w] += arr
        for idx, row in block.iterrows():
            creator = str(row.get("creator", ""))
            cs = cstats[creator]
            n = cs[0]
            vals["creator_hist_n"][idx] = n
            if n > 0:
                vals["creator_r3"][idx] = cs[1] / n
                vals["creator_r5"][idx] = cs[2] / n
                vals["creator_r10"][idx] = cs[3] / n
                vals["creator_logmax"][idx] = cs[4] / n
                vals["creator_heldpay"][idx] = cs[5] / n
            cur = exp_map.get(str(row.mint), [])
            vals["wallet_current_n"][idx] = len(cur)
            if cur:
                ww = np.array([max(float(v), 0.0) for _, v in cur], dtype=np.float64)
                if ww.sum() <= 0:
                    ww[:] = 1
                ww /= ww.sum()
                known = []
                for j, (w, _) in enumerate(cur):
                    st = wstats[w]
                    if st[0] > 0:
                        known.append((j, st))
                vals["wallet_known_n"][idx] = len(known)
                vals["wallet_known_share"][idx] = len(known) / max(len(cur), 1)
                if known:
                    wi = np.array([ww[j] for j, _ in known], dtype=np.float64)
                    wi /= wi.sum()
                    ns = np.array([st[0] for _, st in known])
                    r3 = np.array([st[1] / st[0] for _, st in known])
                    r5 = np.array([st[2] / st[0] for _, st in known])
                    r10 = np.array([st[3] / st[0] for _, st in known])
                    lm = np.array([st[4] / st[0] for _, st in known])
                    hp = np.array([st[5] / st[0] for _, st in known])
                    vals["wallet_hist_n_wavg"][idx] = np.dot(wi, ns)
                    vals["wallet_hist_n_max"][idx] = ns.max()
                    vals["wallet_r3_wavg"][idx] = np.dot(wi, r3)
                    vals["wallet_r5_wavg"][idx] = np.dot(wi, r5)
                    vals["wallet_r10_wavg"][idx] = np.dot(wi, r10)
                    vals["wallet_logmax_wavg"][idx] = np.dot(wi, lm)
                    vals["wallet_heldpay_wavg"][idx] = np.dot(wi, hp)
                    m2 = ns >= 2
                    vals["wallet_r5_best2"][idx] = r5[m2].max() if m2.any() else 0
            if int(row._is_train) == 1 and np.isfinite(row.max_x) and np.isfinite(row.finalx):
                wallets = [w for w, _ in cur]
                pending.append((int(row.mt) + 7201, creator, wallets, float(row.max_x), float(row.finalx)))
    for n, v in vals.items():
        out[n] = v
    return out

def add_rowwise_logs(x):
    out = x.copy()
    keys = ["_n", "wallets", "_sol", "depth", "gas", "fee", "duration", "activity", "hist_n", "pre_total", "pre_failed", "migration_sol", "age_sec"]
    skip = {"mint", "mt", "day", "_is_train", "finalx", "max_x"}
    for c in list(out.columns):
        if c in skip or not pd.api.types.is_numeric_dtype(out[c]):
            continue
        if not any(k in c for k in keys):
            continue
        v = pd.to_numeric(out[c], errors="coerce")
        if (v.dropna() >= 0).all():
            out[f"lg_{c}"] = np.log1p(v)
    return out


def feature_columns(x):
    banned = {"mint", "mt", "day", "_is_train", "finalx", "max_x", "creator"}
    cols = []
    tr = x[x._is_train.eq(1)]
    for c in x.columns:
        if c in banned or not pd.api.types.is_numeric_dtype(x[c]):
            continue
        v = pd.to_numeric(tr[c], errors="coerce")
        if v.notna().sum() < max(20, int(0.01 * len(tr))):
            continue
        if v.nunique(dropna=True) <= 1:
            continue
        cols.append(c)
    return cols


def mat(x, cols):
    a = x[cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return a.values


def expanded_matrix(X, tp=TP_GRID):
    n = len(X)
    t = np.tile(tp, n).astype(np.float32)
    z = np.repeat(X, len(tp), axis=0)
    return np.column_stack([z, t, np.log(t), 1.0 / t]).astype(np.float32), t


def fit_reach(X, ymax, seed, trees=300):
    Xe, t = expanded_matrix(X)
    y = (np.repeat(ymax.astype(np.float32), len(TP_GRID)) >= t).astype(np.uint8)
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=trees, learning_rate=0.03, num_leaves=15, max_depth=-1,
        min_child_samples=90, subsample=0.82, subsample_freq=1, colsample_bytree=0.78,
        reg_alpha=0.7, reg_lambda=6.0, max_bin=127, n_jobs=N_JOBS, random_state=seed,
        verbosity=-1, deterministic=True, force_col_wise=True
    )
    model.fit(Xe, y)
    return model


def fit_miss(X, ymax, finalx, seed, trees=260):
    Xe, t = expanded_matrix(X)
    yymax = np.repeat(ymax.astype(np.float32), len(TP_GRID))
    miss = yymax < t
    held = np.repeat(np.maximum(finalx.astype(np.float32) - 1.3, -1.0), len(TP_GRID))
    model = lgb.LGBMRegressor(
        objective="huber", alpha=0.80, n_estimators=trees, learning_rate=0.03, num_leaves=15,
        min_child_samples=110, subsample=0.85, subsample_freq=1, colsample_bytree=0.80,
        reg_alpha=0.8, reg_lambda=7.0, max_bin=127, n_jobs=N_JOBS, random_state=seed,
        verbosity=-1, deterministic=True, force_col_wise=True
    )
    model.fit(Xe[miss], held[miss])
    return model


def predict_models(reach_models, miss_models, X):
    Xe, _ = expanded_matrix(X)
    p = np.mean([m.predict_proba(Xe)[:, 1] for m in reach_models], axis=0).reshape(len(X), len(TP_GRID))
    miss = np.mean([m.predict(Xe) for m in miss_models], axis=0).reshape(len(X), len(TP_GRID))
    p = np.minimum.accumulate(p, axis=1)
    miss = np.clip(miss, -1.0, TP_GRID[None, :] - 1.300001)
    return p, miss


def fit_calibrator(raw_p, y_max):
    n = len(raw_p)
    p = np.clip(raw_p.reshape(-1), 1e-5, 1 - 1e-5)
    t = np.tile(TP_GRID, n)
    y = (np.repeat(y_max.astype(np.float32), len(TP_GRID)) >= t).astype(np.uint8)
    lp = np.log(p / (1 - p))
    lt = np.log(t)
    z = np.column_stack([lp, lt, lp * lt])
    cal = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
    cal.fit(z, y)
    return cal


def calibrate(cal, p):
    n = len(p)
    q = np.clip(p.reshape(-1), 1e-5, 1 - 1e-5)
    t = np.tile(TP_GRID, n)
    lp = np.log(q / (1 - q))
    lt = np.log(t)
    z = np.column_stack([lp, lt, lp * lt])
    r = cal.predict_proba(z)[:, 1].reshape(n, len(TP_GRID))
    return np.minimum.accumulate(r, axis=1)


def pnl_for(ymax, finalx, tp):
    tp = np.asarray(tp, dtype=np.float64)
    return np.where(ymax >= tp, tp - 1.3, np.maximum(finalx - 1.3, -1.0))



REFERENCE_COLUMNS = ['pre_total', 'pre_failed', 'entry', 'fail_ratio', 'log_pre_total', 'log_pre_failed', 'log_entry', 'age_sec', 'log_age_sec', 'bundle_size', 'gas_used', 'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes', 'bundled_buys', 'bundled_buys_count', 'dev_balance', 'creation_ix_index', 'pf_program_index', 'direct_pf_invocation', 'is_cashback_enabled', 'bundled_share_supply', 'dev_share_supply', 'bundle_buy_per_count', 'dev_vs_bundle', 'migration_sol', 'log_migration_sol', 'migration_tx_idx', 'creator_is_migrator', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'name_len', 'name_digits', 'name_upper', 'name_nonascii', 'name_spaces', 'name_uniq_ratio', 'symbol_len', 'symbol_digits', 'symbol_upper', 'symbol_nonascii', 'symbol_spaces', 'symbol_uniq_ratio', 'name_symbol_same', 'url_len', 'url_ipfs', 'url_json', 'url_http', 'bundle_struct_len', 'bundle_B_ops', 'bundle_T_ops', 'bundle_ATA_ops', 'bundle_GL_ops', 'token2022', 'c_n', 'c_wallets', 'c_sol', 'c_sol_max', 'c_sol_med', 'c_tok', 'c_buy_n', 'c_buy_sol', 'c_buy_sol_max', 'c_sell_sol', 'c_ts_first', 'c_ts_last', 'c_price_first', 'c_price_last', 'c_price_min', 'c_price_max', 'c_late600_sol', 'c_late120_sol', 'c_late30_sol', 'c_late600_n', 'c_late120_n', 'c_late30_n', 'c_gas_mean', 'c_fee_mean', 'c_cu_mean', 'c_holder_rewards', 'c_fee_mismatch', 'c_sell_n', 'c_buy_share', 'c_net_buy_share', 'c_duration', 'c_late600_vol_share', 'c_late120_vol_share', 'c_late30_vol_share', 'c_late600_n_share', 'c_late120_n_share', 'c_late30_n_share', 'c_price_ret', 'c_peak_drawdown', 'c_price_range', 'c_price_position', 'c_wallet_vol', 'c_wallet_top1', 'c_wallet_top3', 'c_top1_share', 'c_top3_share', 'c_hhi', 'c_slot_max', 'c_slot_clusters', 'c_clustered_trades', 'c_slot_n', 'c_roundtrip_wallets', 'cf_n', 'cf_wallets', 'cf_buy_n', 'cf_recent60', 'cf_recent600', 'cf_gas_mean', 'cf_gas_max', 'cf_fee_mean', 'cf_cu_mean', 'cf_minout_nonzero', 'cf_maxin_nonzero', 'cf_buy_share', 'cf_recent60_share', 'cf_recent600_share', 'a_n', 'a_wallets', 'a_sol', 'a_sol_max', 'a_sol_med', 'a_tok', 'a_buy_n', 'a_buy_sol', 'a_buy_sol_max', 'a_sell_sol', 'a_price_first', 'a_price_last', 'a_price_min', 'a_price_max', 'a_depth_first', 'a_depth_last', 'a_depth_min', 'a_depth_max', 'a_fee_mismatch', 'a_exact_quote', 'a_gas_mean', 'a_gas_max', 'a_fee_mean', 'a_cu_mean', 'a_lp_fee', 'a_protocol_fee', 'a_creator_fees', 'a_creator_trade_share', 'a_creator_buy_sol', 'a_creator_sell_sol', 'a_w0_n', 'a_w1_n', 'a_w2_n', 'a_w3_n', 'a_w0_sol', 'a_w1_sol', 'a_w2_sol', 'a_w3_sol', 'a_w0_buy_sol', 'a_w1_buy_sol', 'a_w2_buy_sol', 'a_w3_buy_sol', 'a_sell_n', 'a_buy_share', 'a_net_buy_share', 'a_price_ret', 'a_peak_drawdown', 'a_price_range', 'a_price_position', 'a_depth_ret', 'a_depth_range', 'a_flow_accel', 'a_late_early', 'a_buy_pressure_early', 'a_buy_pressure_late', 'a_buy_pressure_delta', 'a_buy_pressure_0_15', 'a_buy_pressure_45_60', 'a_wallet_vol', 'a_wallet_top1', 'a_wallet_top3', 'a_top1_share', 'a_top3_share', 'a_hhi', 'a_slot_max', 'a_slot_clusters', 'a_clustered_trades', 'a_slot_n', 'a_roundtrip_wallets', 'cross_wallet_overlap_n', 'cross_wallet_overlap_amm_share', 'cross_wallet_overlap_curve_share', 'raw_fail_share', 'amm_curve_trade_ratio', 'amm_curve_wallet_ratio', 'amm_curve_sol_ratio', 'amm_turnover_depth', 'amm_buy_depth', 'amm_max_buy_depth', 'amm_late_depth', 'creator_sell_depth', 'organic_late_flow', 'insider_overhang', 'depth_vs_migration', 'activity_15m', 'activity_1h', 'activity_6h', 'activity_24h', 'mkt_6h_n', 'mkt_6h_r3', 'mkt_6h_r5', 'mkt_6h_r10', 'mkt_6h_heldpay', 'mkt_6h_logmax', 'mkt_24h_n', 'mkt_24h_r3', 'mkt_24h_r5', 'mkt_24h_r10', 'mkt_24h_heldpay', 'mkt_24h_logmax', 'mkt_3d_n', 'mkt_3d_r3', 'mkt_3d_r5', 'mkt_3d_r10', 'mkt_3d_heldpay', 'mkt_3d_logmax', 'reg_1h_pre_total', 'reg_6h_pre_total', 'reg_1h_pre_failed', 'reg_6h_pre_failed', 'reg_1h_a_sol', 'reg_6h_a_sol', 'reg_1h_a_buy_share', 'reg_6h_a_buy_share', 'reg_1h_a_price_ret', 'reg_6h_a_price_ret', 'reg_1h_a_flow_accel', 'reg_6h_a_flow_accel', 'reg_1h_a_depth_ret', 'reg_6h_a_depth_ret', 'creator_hist_n', 'creator_r3', 'creator_r5', 'creator_r10', 'creator_logmax', 'creator_heldpay', 'wallet_current_n', 'wallet_known_n', 'wallet_known_share', 'wallet_hist_n_wavg', 'wallet_hist_n_max', 'wallet_r3_wavg', 'wallet_r5_wavg', 'wallet_r10_wavg', 'wallet_r5_best2', 'wallet_logmax_wavg', 'wallet_heldpay_wavg', 'lg_pre_total', 'lg_pre_failed', 'lg_log_pre_total', 'lg_log_pre_failed', 'lg_age_sec', 'lg_log_age_sec', 'lg_gas_used', 'lg_migration_sol', 'lg_log_migration_sol', 'lg_name_nonascii', 'lg_symbol_nonascii', 'lg_c_n', 'lg_c_wallets', 'lg_c_sol', 'lg_c_sol_max', 'lg_c_sol_med', 'lg_c_buy_n', 'lg_c_buy_sol', 'lg_c_buy_sol_max', 'lg_c_sell_sol', 'lg_c_late600_sol', 'lg_c_late120_sol', 'lg_c_late30_sol', 'lg_c_late600_n', 'lg_c_late120_n', 'lg_c_late30_n', 'lg_c_gas_mean', 'lg_c_fee_mean', 'lg_c_fee_mismatch', 'lg_c_sell_n', 'lg_c_net_buy_share', 'lg_c_duration', 'lg_c_late600_n_share', 'lg_c_late120_n_share', 'lg_c_late30_n_share', 'lg_c_slot_n', 'lg_c_roundtrip_wallets', 'lg_cf_n', 'lg_cf_wallets', 'lg_cf_buy_n', 'lg_cf_gas_mean', 'lg_cf_gas_max', 'lg_cf_fee_mean', 'lg_cf_minout_nonzero', 'lg_cf_maxin_nonzero', 'lg_a_n', 'lg_a_wallets', 'lg_a_sol', 'lg_a_sol_max', 'lg_a_sol_med', 'lg_a_buy_n', 'lg_a_buy_sol', 'lg_a_buy_sol_max', 'lg_a_sell_sol', 'lg_a_depth_first', 'lg_a_depth_last', 'lg_a_depth_min', 'lg_a_depth_max', 'lg_a_fee_mismatch', 'lg_a_gas_mean', 'lg_a_gas_max', 'lg_a_fee_mean', 'lg_a_lp_fee', 'lg_a_protocol_fee', 'lg_a_creator_fees', 'lg_a_creator_buy_sol', 'lg_a_creator_sell_sol', 'lg_a_w0_n', 'lg_a_w1_n', 'lg_a_w2_n', 'lg_a_w3_n', 'lg_a_w0_sol', 'lg_a_w1_sol', 'lg_a_w2_sol', 'lg_a_w3_sol', 'lg_a_w0_buy_sol', 'lg_a_w1_buy_sol', 'lg_a_w2_buy_sol', 'lg_a_w3_buy_sol', 'lg_a_sell_n', 'lg_a_depth_range', 'lg_a_slot_n', 'lg_a_roundtrip_wallets', 'lg_cross_wallet_overlap_n', 'lg_amm_curve_sol_ratio', 'lg_amm_turnover_depth', 'lg_amm_buy_depth', 'lg_amm_max_buy_depth', 'lg_amm_late_depth', 'lg_creator_sell_depth', 'lg_depth_vs_migration', 'lg_activity_15m', 'lg_activity_1h', 'lg_activity_6h', 'lg_activity_24h', 'lg_mkt_6h_n', 'lg_mkt_24h_n', 'lg_mkt_3d_n', 'lg_reg_1h_pre_total', 'lg_reg_6h_pre_total', 'lg_reg_1h_pre_failed', 'lg_reg_6h_pre_failed', 'lg_reg_1h_a_sol', 'lg_reg_6h_a_sol', 'lg_reg_6h_a_depth_ret', 'lg_creator_hist_n', 'lg_wallet_current_n', 'lg_wallet_known_n', 'lg_wallet_hist_n_wavg', 'lg_wallet_hist_n_max']

"""Causal, uncalibrated reference benchmark with fixed margin 0 / maximum TP10."""
import time,json,hashlib,gc
from pathlib import Path
import numpy as np
import pandas as pd
import reference_causal_model as r
from reference_schema import REFERENCE_COLUMNS
from pipeline import validate_submission

def finish_history(x,exposure):
    x=r.add_market_history(x)
    x=r.add_unlabeled_regime(x,['pre_total','pre_failed','a_sol','a_buy_share','a_price_ret','a_flow_accel','a_depth_ret'])
    x=r.add_identity_history(x,exposure)
    for col in REFERENCE_COLUMNS:
        if col.startswith('lg_'):
            v=pd.to_numeric(x[col[3:]],errors='coerce');x[col]=np.log1p(v.where(v>=0))
    assert set(REFERENCE_COLUMNS)<=set(x)
    return x

def predict_reference(train,test):
    X=r.mat(train,REFERENCE_COLUMNS);Z=r.mat(test,REFERENCE_COLUMNS)
    ym=train.max_x.to_numpy();yf=train.finalx.to_numpy()
    reach=[r.fit_reach(X,ym,r.SEED+1000+s,trees=360) for s in [0,17]]
    miss=[r.fit_miss(X,ym,yf,r.SEED+2000+s,trees=300) for s in [0,17]]
    p,m=r.predict_models(reach,miss,Z)
    ev=p*(r.TP_GRID[None,:]-1.3)+(1-p)*m;ev[:,r.TP_GRID>10]=-1e9
    ix=ev.argmax(axis=1);tp=np.where(ev[np.arange(len(ev)),ix]>0,r.TP_GRID[ix],0.)
    pp,mm=r.predict_models(reach,miss,Z[:5]);np.testing.assert_allclose(pp,p[:5],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(mm,m[:5],atol=1e-12,rtol=1e-12)
    return tp,ev

def run(root=None,output=None,cache=None):
    begun=time.time()
    if root is None:root=next(p for p in [Path('/kaggle/input/competitions/memecoins-pump-or-dump'),Path('/kaggle/input/memecoins-pump-or-dump')] if (p/'train.csv').exists())
    root=Path(root);out=Path(output or '/kaggle/working');out.mkdir(exist_ok=True,parents=True)
    train=pd.read_csv(root/'train.csv');test=pd.read_csv(root/'test.csv');sample=pd.read_csv(root/'sample_submission.csv')
    assert train.mint.is_unique and test.mint.is_unique and set(train.mint).isdisjoint(test.mint) and test.day.nunique()==1
    start=pd.Timestamp(test.day.iloc[0],tz='UTC').timestamp();assert (train.mt<start-7200).all()
    train=train[train.mt>=start-30*86400].copy();train['_is_train']=1;test['_is_train']=0
    base=pd.concat([train,test],ignore_index=True)
    if cache:x=pd.read_parquet(Path(cache)/'reference_features.parquet')
    else:
        creation=pd.read_csv(root/'pumpfun_token_creation.csv',low_memory=False);migrations=pd.read_csv(root/'pfamm_migrations.csv',low_memory=False)
        x=r.launch_features(base,creation,migrations);tape,exposure=r.extract_tape_features(root,base);x=r.add_cross_microstructure(x.merge(tape,on='mint',how='left',validate='one_to_one'))
        before_history=x.copy();x=finish_history(x,exposure)
        # Rebuilding with all later test tokens removed must leave an early token unchanged.
        early=base.loc[base._is_train.eq(0)].sort_values('mt').mint.iloc[:5]
        keep=before_history._is_train.eq(1)|before_history.mint.isin(early)
        prefix=finish_history(before_history[keep].reset_index(drop=True),exposure[exposure.mint.isin(before_history.loc[keep,'mint'])])
        np.testing.assert_allclose(r.mat(x.set_index('mint').reindex(early),REFERENCE_COLUMNS),r.mat(prefix.set_index('mint').reindex(early),REFERENCE_COLUMNS),atol=1e-6,rtol=1e-6,equal_nan=True)
        x.to_parquet(out/'reference_features.parquet',index=False)
    x=x.set_index('mint').reindex(base.mint).reset_index();assert x.mint.equals(base.mint)
    tr=x[x._is_train.eq(1)];te=x[x._is_train.eq(0)];tp,ev=predict_reference(tr,te)
    sub=sample[['mint']].merge(pd.DataFrame({'mint':te.mint,'tp':tp}),on='mint',validate='one_to_one');validate_submission(sub,sample);sub.to_csv(out/'submission.csv',index=False)
    diag=pd.DataFrame(ev,columns=[f'ev_{t:g}' for t in r.TP_GRID]);diag['mint']=te.mint.to_numpy();diag['tp']=tp;diag.to_csv(out/'prediction_diagnostics.csv',index=False)
    report=dict(test_day=str(test.day.iloc[0]),tokens=len(test),trades=int(sub.tp.gt(0).sum()),features=len(REFERENCE_COLUMNS),training_rows=len(tr),policy=dict(margin=0,cap=10,calibration='raw',top_k=None),future_test_removal_invariance=True,runtime_seconds=time.time()-begun,submission_sha256=hashlib.sha256((out/'submission.csv').read_bytes()).hexdigest(),input_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['train.csv','test.csv']})
    (out/'run_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--output');p.add_argument('--cache');a=p.parse_args();run(a.root,a.output,a.cache)

from solution_reference import run
run()
```


# ev_rug_risk

## markdown
# Causal expected-value strategy for Pump or Dump

Trains from scratch, CPU only, without internet. Every token receives the level with
the largest estimated expected PnL; positions need an extra positive-EV margin.
No test ranking, buy cap, external token lookups or embedded model weights.
Bundling, developer holdings, concentration, round trips, reserve depth and
historical creator/wallet results are inputs; bundle size alone is not a scam verdict.
Seven daily forward checks use a strict two-hour embargo. All targets obey [3,100].

Feature aggregation informed by the official Parrot Explorator starter notebooks
and the public Artem Goncharov causal-reference benchmark. Current direction and
ordering follow the October 1 dataset contract.


## code (trimmed)
```
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='4'

"""Snapshot-only microstructure and strictly historical participant reputation.

Aggregation ideas informed by the official Parrot Explorator starters and
artemgoncarov/pumpfun-causal-reference-benchmark (public Kaggle notebooks).
Current normalized direction and file order follow the October 1 data contract.
"""
from pathlib import Path
import gc
import time
import numpy as np
import pandas as pd

WSOL = 'So11111111111111111111111111111111111111112'

def tape_path(root, day, kind):
    for p in [Path(root)/f'day_{day}_{kind}_all_swaps.parquet',
              Path(root)/'trades'/f'day={day}'/f'{kind}_all_swaps.parquet']:
        if p.exists(): return p
    raise FileNotFoundError(f'{day} {kind}')

def prepare(d, amm):
    d = d.loc[d.ts_rel.le(60) & (d.ts_rel.ge(0) if amm else True)].copy()
    if amm:
        d = d.rename(columns={'signing_wallet':'wallet'})
        reverse = d.base_token.str.rstrip('\x00').eq(WSOL)
        d['depth'] = np.where(reverse,d.pool_base_token_reserves_after,d.pool_quote_token_reserves_after)/1e9
    # Already normalized to token; no base/quote XOR. Preserve file order.
    d['buy'] = d.direction.str.upper().str.startswith('B')
    d['price'] = d.new_price.where(d.new_price.gt(0))
    for name, value in [('signed',np.where(d.buy,d.sol,-d.sol)),
                        ('buy_sol',np.where(d.buy,d.sol,0)),('sell_sol',np.where(d.buy,0,d.sol)),
                        ('buy_tok',np.where(d.buy,d.tok,0)),('sell_tok',np.where(d.buy,0,d.tok))]:
        d[name]=value
    d['sponsored'] = d.fee_payer.ne(d.wallet).astype('int8')
    return d

def aggregate(d, prefix, detailed=True):
    g=d.groupby('mint',sort=False)
    f=g.agg(n=('sol','size'),volume=('sol','sum'),wallets=('wallet','nunique'),
            buys=('buy_sol','sum'),sells=('sell_sol','sum'),net=('signed','sum'),
            largest=('sol','max'),median=('sol','median'),first=('price','first'),
            last=('price','last'),high=('price','max'),low=('price','min'),
            t_first=('ts_rel','min'),t_last=('ts_rel','max'),sponsored=('sponsored','mean'),
            gas=('provided_gas_fee','mean'),fee=('fee','mean'))
    f['pressure']=f.buys/f.volume.replace(0,np.nan)
    f['return']=f['last']/f['first']; f['at_high']=f['last']/f.high
    f['range']=f.high/f.low;f['trades_per_wallet']=f.n/f.wallets
    if detailed:
        w=d.groupby(['mint','wallet'],sort=False).agg(volume=('sol','sum'),buys=('buy_sol','sum'),sells=('sell_sol','sum'),tokens=('buy_tok','sum'),sold=('sell_tok','sum'))
        share=w.volume/w.groupby(level=0).volume.transform('sum').replace(0,np.nan)
        f['hhi']=share.pow(2).groupby(level=0).sum();f['top1']=share.groupby(level=0).max()
        f['roundtrips']=((w.buys>0)&(w.sells>0)).groupby(level=0).sum()/f.wallets
        f['unique_buyers']=d[d.buy].groupby('mint').wallet.nunique()
        f['unique_sellers']=d[~d.buy].groupby('mint').wallet.nunique()
        f['largest_buy']=d[d.buy].groupby('mint').sol.max();f['largest_sell']=d[~d.buy].groupby('mint').sol.max()
        net_tok=(w.tokens-w.sold).clip(lower=0)
        f['holder_hhi']=(net_tok/net_tok.groupby(level=0).transform('sum').replace(0,np.nan)).pow(2).groupby(level=0).sum()
        ret=np.log(d.price).groupby(d.mint).diff()
        f['rv']=ret.pow(2).groupby(d.mint).sum().pow(.5)
        f['max_drawdown']=(d.price/d.groupby('mint').price.cummax()-1).groupby(d.mint).min()
        f['slot_peak']=d.groupby(['mint','slot']).size().groupby(level=0).max()/f.n
    if 'depth' in d:
        f['depth_last']=g.depth.last();f['depth_change']=g.depth.last()/g.depth.first()
    return f.add_prefix(prefix+'_')

def one_day(root,day,mints):
    common=['mint','ts_rel','slot','direction','sol','tok','fee_payer','new_price','provided_gas_fee','fee']
    c=pd.read_parquet(tape_path(root,day,'pumpfun'),columns=common+['wallet','failed'])
    a=pd.read_parquet(tape_path(root,day,'pumpswap'),columns=common+['signing_wallet','base_token','pool_base_token_reserves_after','pool_quote_token_reserves_after'])
    c=prepare(c[c.mint.isin(mints)],False);a=prepare(a[a.mint.isin(mints)],True)
    ok=c[c.failed.eq(0)]
    f=aggregate(ok,'curve').join(aggregate(a,'amm'),how='outer')
    f['curve_failed']=c[c.failed.ne(0)].groupby('mint').size().reindex(f.index).fillna(0)
    f['failed_buyshare']=c[c.failed.ne(0)].groupby('mint').buy.mean()
    f['failed_gas']=c[c.failed.ne(0)].groupby('mint').provided_gas_fee.mean()
    f['failed_recent60']=c[c.failed.ne(0)&c.ts_rel.ge(-60)].groupby('mint').size().reindex(f.index).fillna(0)
    for lo,hi in [(0,5),(5,15),(15,30),(30,45),(45,60)]:
        z=a[a.ts_rel.ge(lo)&(a.ts_rel.le(hi) if hi==60 else a.ts_rel.lt(hi))]
        f=f.join(aggregate(z,f'amm_{lo}_{hi}',False))
    for sec in [30,120,600]:
        f=f.join(aggregate(ok[ok.ts_rel.ge(-sec)],f'curve_recent{sec}',False))
    f=f.copy()
    f['amm_acceleration']=f.amm_45_60_volume/(f.amm_0_5_volume+f.amm_5_15_volume+1e-6)
    f['migration_pop']=f.amm_first/f.curve_last
    f['turnover_depth']=f.amm_volume/f.amm_depth_last
    f['late_depth']=f.amm_45_60_buys/f.amm_depth_last
    f['entry']=f.amm_last/1000
    f['pre_total']=f.curve_n.fillna(0)+f.amm_n.fillna(0)
    f['failure_share']=f.curve_failed/(f.curve_failed+f.pre_total)
    f['amm_curve_ratio']=f.amm_wallets/f.curve_wallets
    edges=[]
    for df,phase in [(ok,'curve'),(a,'amm')]:
        w=df.groupby(['mint','wallet'],sort=False).agg(buy=('buy_sol','sum'),sell=('sell_sol','sum'),buy_tok=('buy_tok','sum'),sell_tok=('sell_tok','sum'),arrival=('ts_rel','min')).reset_index()
        w['phase']=phase;edges.append(w)
    # Raw price levels replaced by dimensionless path statistics and entry.
    f=f.drop(columns=[x for x in f if x.endswith(('_first','_last','_high','_low')) and not x.endswith(('at_high','depth_last','t_first','t_last'))])
    return f,pd.concat(edges,ignore_index=True)

def launch(rows,root):
    cre=pd.read_csv(Path(root)/'pumpfun_token_creation.csv',low_memory=False).drop_duplicates('mint').set_index('mint').reindex(rows.mint)
    f=pd.DataFrame(index=cre.index)
    for col in ['bundle_size','bundled_buys','bundled_buys_count','dev_balance','gas_used','amount_of_instructions','amount_of_lookup_reads','amount_of_lookup_writes','direct_pf_invocation','creation_ix_index','pf_program_index','is_cashback_enabled']:
        if col in cre:f[col]=pd.to_numeric(cre[col],errors='coerce')
    f['age_s']=rows.set_index('mint').mt-cre.created_ts
    f['dev_share']=f.dev_balance/1e15;f['bundle_share']=f.bundled_buys/1e15
    for col in ['name','symbol']:
        s=cre[col].fillna('').astype(str)
        f[col+'_len']=s.str.len();f[col+'_digits']=s.str.count(r'\d');f[col+'_spaces']=s.str.count(' ')
        f[col+'_upper']=s.apply(lambda v:sum(ch.isupper() for ch in v)/max(len(v),1))
    f['same_name']=cre.name.fillna('').str.lower().eq(cre.symbol.fillna('').str.lower()).astype(int)
    bs=cre.bundle_structure.fillna('')
    f['bundle_ops']=bs.str.split().str.len();f['bundle_bops']=bs.str.count(r'\dB\d')
    f['token2022']=~cre.token_program.fillna('').str.startswith('Tokenkeg')
    mig=pd.read_csv(Path(root)/'pfamm_migrations.csv').drop_duplicates('mint').set_index('mint').reindex(rows.mint)
    f['migration_sol']=pd.to_numeric(mig.sol_amount,errors='coerce')/1e9
    return f,cre.creator

def history(rows,edges,creators):
    """Daily frozen histories match daily inference; exclude label windows by 7201s.

    No current-day labels, no future test rows, no test-fitted statistics.
    History values for training rows are computed using their own day's past.
    """
    rows=rows.copy();rows['creator']=rows.mint.map(creators)
    metrics=['hit3','hit5','hit10','held','logmax']
    for t in [3,5,10]:rows['hit'+str(t)]=np.where(rows.max_x.notna(),rows.max_x.ge(t).astype(float),np.nan)
    rows['held']=np.maximum(rows.final_x-1.3,-1).clip(upper=20)
    rows['logmax']=np.log1p(rows.max_x.clip(0,100))
    parts=[]
    for day in sorted(rows.day.unique()):
        start=pd.Timestamp(day,tz='UTC').timestamp()
        prior=rows[rows.mt.lt(start-7200)&rows.max_x.notna()]
        current=rows[rows.day.eq(day)]
        assert (prior.mt+3660<start).all()
        priors=prior[metrics].mean().fillna(0)
        f=pd.DataFrame(index=pd.Index(current.mint,name='mint'))
        cc=prior.groupby('creator').size();cm=prior.groupby('creator')[metrics].sum().add(priors*10).div(cc+10,axis=0)
        f['creator_count']=current.creator.map(cc).fillna(0).to_numpy()
        for m in metrics:f['creator_'+m]=current.creator.map(cm[m]).fillna(priors[m]).to_numpy()
        for phase in ['curve','amm']:
            e=edges[edges.phase.eq(phase)&edges.buy.gt(0)]
            p=e[e.mint.isin(prior.mint)].merge(prior[['mint']+metrics],on='mint',validate='many_to_one')
            count=p.groupby('wallet').size()
            sums=p.groupby('wallet')[metrics].sum()
            q=e[e.mint.isin(current.mint)].copy()
            q['count']=q.wallet.map(count).fillna(0)
            for strength in [3,20]:
                means=sums.add(priors*strength).div(count+strength,axis=0)
                for m in ['hit3','hit5','hit10','held']:
                    col=f'{phase}_rep{strength}_{m}'
                    q['score']=q.wallet.map(means[m]).fillna(priors[m])
                    f[col+'_mean']=q.groupby('mint').score.mean()
                    f[col+'_max']=q.groupby('mint').score.max()
                    f[col+'_weighted']=(q.score*q.buy).groupby(q.mint).sum()/q.groupby('mint').buy.sum()
            f[phase+'_known_share']=q.assign(known=q['count'].gt(0)).groupby('mint').known.mean()
            f[phase+'_history_mean']=q.groupby('mint')['count'].mean()
            f[phase+'_history_max']=q.groupby('mint')['count'].max()
        recent=prior[prior.mt.ge(start-3*86400)]
        f['regime_count']=len(recent)
        for m in metrics:f['regime_'+m]=recent[m].mean()
        parts.append(f)
    return pd.concat(parts).reindex(rows.mint)

def build_features(rows,root,cache=None):
    start=time.time();frames=[];edges=[]
    if cache:Path(cache).mkdir(parents=True,exist_ok=True)
    days=sorted(rows.day.unique())
    for i,day in enumerate(days):
        fp=Path(cache)/f'{day}_f.parquet' if cache else None
        ep=Path(cache)/f'{day}_e.parquet' if cache else None
        if fp and fp.exists() and ep.exists():f,e=pd.read_parquet(fp),pd.read_parquet(ep)
        else:
            f,e=one_day(root,day,set(rows.loc[rows.day.eq(day),'mint']))
            if fp:f.to_parquet(fp);e.to_parquet(ep,index=False)
        frames.append(f);edges.append(e);gc.collect()
        print(f'Features {i+1}/{len(days)} {time.time()-start:.1f}s',flush=True)
    f=pd.concat(frames).reindex(rows.mint);e=pd.concat(edges,ignore_index=True)
    lf,creators=launch(rows,root);f=f.join(lf)
    h=history(rows,e,creators);f=f.join(h).copy()
    f['hour_sin']=np.sin(2*np.pi*(rows.mt.to_numpy()%86400)/86400)
    f['hour_cos']=np.cos(2*np.pi*(rows.mt.to_numpy()%86400)/86400)
    f=f.replace([np.inf,-np.inf],np.nan).astype('float32')
    assert f.index.is_unique
    print(f'{len(f)} rows, {len(f.columns)} features, {time.time()-start:.1f}s',flush=True)
    return f,e,creators

"""Expected-value models, temporal validation and per-token policies."""
import numpy as np
import pandas as pd
import lightgbm as lgb

LEVELS=np.array([3.,3.5,4.,5.,6.,7.5,10.,15.,20.,30.,50.,100.])
CONFIGS={
    'reach15':dict(family='reach',leaves=15,trees=350,child=100,reg=15),
    'reach31':dict(family='reach',leaves=31,trees=300,child=80,reg=20),
    'poisson':dict(family='poisson',leaves=15,trees=280,child=100,reg=20),
    'utility':dict(family='utility',leaves=15,trees=250,child=100,reg=30),
    'pooled':dict(family='pooled',leaves=15,trees=400,child=120,reg=15),
    'catboost':dict(family='catboost',leaves=15,trees=450,child=100,reg=20),
}

def payoff(tp,max_x,final_x):
    tp=np.asarray(tp,dtype=float)
    if not np.all(np.isfinite(tp)&((tp==0)|((tp>=3)&(tp<=100)))):raise ValueError('Illegal take profit')
    return np.where(tp==0,0,np.where(np.asarray(max_x)>=tp,tp-1.3,np.maximum(np.asarray(final_x)-1.3,-1)))

def predict_ev(x,rows,z,config,seeds=(42,)):
    if config=='ensemble':
        a,pa=predict_ev(x,rows,z,'reach15',seeds)
        b,pb=predict_ev(x,rows,z,'reach31',seeds)
        return (a+b)/2,(pa+pb)/2
    cfg=CONFIGS[config] if isinstance(config,str) else config
    predictions=[];probs=[]
    for seed in seeds:
        params=dict(n_estimators=cfg['trees'],learning_rate=.035,num_leaves=cfg['leaves'],
                    min_child_samples=cfg['child'],reg_lambda=cfg['reg'],reg_alpha=.2,
                    colsample_bytree=.8,subsample=.85,subsample_freq=1,n_jobs=4,
                    random_state=seed,verbosity=-1,deterministic=True,force_col_wise=True)
        pp=[];ee=[]
        if cfg['family']=='catboost':
            from catboost import CatBoostRegressor
            target=np.column_stack([np.minimum(payoff(np.full(len(rows),t),rows.max_x,rows.final_x),t-1.3) for t in LEVELS])
            m=CatBoostRegressor(iterations=cfg['trees'],depth=5,learning_rate=.04,loss_function='MultiRMSE',l2_leaf_reg=20,thread_count=4,random_seed=seed,verbose=False,allow_writing_files=False)
            m.fit(x.fillna(-999),target);predictions.append(m.predict(z.fillna(-999)));continue
        if cfg['family']=='pooled':
            def expand(a):
                return np.column_stack([np.repeat(np.asarray(a),len(LEVELS),axis=0),np.tile(np.log(LEVELS),len(a))]).astype('float32')
            xx=expand(x);zz=expand(z);t=np.tile(LEVELS,len(rows))
            y=(np.repeat(rows.max_x.to_numpy(),len(LEVELS))>=t).astype(int)
            model=lgb.LGBMClassifier(monotone_constraints=[0]*len(x.columns)+[-1],**params).fit(xx,y)
            p=model.predict_proba(zz)[:,1].reshape(len(z),len(LEVELS))
            held=np.repeat(np.maximum(rows.final_x.to_numpy()-1.3,-1),len(LEVELS));mask=y==0
            m=lgb.LGBMRegressor(**dict(params,n_estimators=200,num_leaves=7)).fit(xx[mask],np.minimum(held,t-1.3)[mask])
            miss=np.clip(m.predict(zz).reshape(len(z),len(LEVELS)),-1,LEVELS-1.3)
            predictions.append(p*(LEVELS-1.3)+(1-p)*miss);probs.append(p);continue
        for t in LEVELS:
            if cfg['family']=='reach':
                y=rows.max_x.ge(t).astype(int)
                if y.nunique()<2:p=np.full(len(z),y.mean())
                else:p=lgb.LGBMClassifier(**params).fit(x,y).predict_proba(z)[:,1]
                pp.append(p)
            else:
                y=payoff(np.full(len(rows),t),rows.max_x,rows.final_x)
                # Bound isolated final prints for robust fitting; scoring is never clipped.
                y=np.minimum(y,t-1.3)
                if cfg['family']=='poisson':
                    m=lgb.LGBMRegressor(objective='poisson',**params).fit(x,y+1)
                    ee.append(m.predict(z)-1)
                else:
                    m=lgb.LGBMRegressor(**params).fit(x,y);ee.append(m.predict(z))
        if pp:
            p=np.minimum.accumulate(np.column_stack(pp),axis=1)
            # Expected miss payoff fitted per level from misses, rather than -1 assumption.
            misses=[]
            for j,t in enumerate(LEVELS):
                mask=rows.max_x.lt(t).to_numpy()
                held=np.maximum(rows.final_x.to_numpy()-1.3,-1)
                target=np.minimum(held,t-1.3)
                par=dict(params,n_estimators=160,num_leaves=7,min_child_samples=120)
                m=lgb.LGBMRegressor(**par).fit(x.iloc[np.flatnonzero(mask)],target[mask])
                misses.append(np.clip(m.predict(z),-1,t-1.3))
            miss=np.column_stack(misses)
            predictions.append(p*(LEVELS-1.3)+(1-p)*miss);probs.append(p)
        else:predictions.append(np.column_stack(ee))
    return np.mean(predictions,axis=0),np.mean(probs,axis=0) if probs else None

def decide(ev,margin=0,cap=100):
    e=np.asarray(ev).copy();e[:,LEVELS>cap]=-np.inf
    j=e.argmax(axis=1);best=e[np.arange(len(e)),j]
    return np.where(best>margin,LEVELS[j],0)

def summary(rows,tp):
    p=payoff(tp,rows.max_x,rows.final_x);buy=tp>0
    return dict(trades=int(buy.sum()),wins=int((p>0).sum()),hits=int((buy&rows.max_x.ge(tp).to_numpy()).sum()),
                win_rate=float((p>0).sum()/max(buy.sum(),1)),pnl=float(p.sum()),
                mean_pnl=float(p.sum()/max(buy.sum(),1)))

def validate_submission(sub,sample):
    assert list(sub)==['mint','tp']
    assert len(sub)==len(sample) and sub.mint.is_unique and sub.mint.equals(sample.mint)
    payoff(sub.tp,np.zeros(len(sub)),np.zeros(len(sub)))

def load_rows(root):
    from pathlib import Path
    train=pd.read_csv(Path(root)/'train.csv').rename(columns={'finalx':'final_x'})
    test=pd.read_csv(Path(root)/'test.csv')
    train['is_train']=1;test['is_train']=0
    rows=pd.concat([train,test],ignore_index=True)
    rows['day']=pd.to_datetime(rows.mt,unit='s',utc=True).dt.strftime('%Y-%m-%d')
    assert rows.mint.is_unique
    return rows

"""Observable pre-snapshot rug-risk proxies; these are not scam labels."""
import numpy as np
import pandas as pd

def risk_day(root,day,mints,creation):
    common=['mint','ts_rel','slot','direction','sol','tok','fee_payer','new_price','provided_gas_fee','fee']
    c=pd.read_parquet(tape_path(root,day,'pumpfun'),columns=common+['wallet','failed'])
    a=pd.read_parquet(tape_path(root,day,'pumpswap'),columns=common+['signing_wallet','base_token','pool_base_token_reserves_after','pool_quote_token_reserves_after'])
    c=prepare(c[c.mint.isin(mints)&c.failed.eq(0)],False)
    a=prepare(a[a.mint.isin(mints)],True)
    f=pd.DataFrame(index=pd.Index(sorted(mints),name='mint'))
    cr=creation.reindex(f.index)
    combined=pd.concat([c[['mint','wallet','buy_sol','sell_sol','buy_tok','sell_tok','fee_payer','slot']],a[['mint','wallet','buy_sol','sell_sol','buy_tok','sell_tok','fee_payer','slot']]],ignore_index=True)
    creator=combined.wallet.eq(combined.mint.map(cr.creator))
    f['risk_creator_bought']=combined[creator].groupby('mint').buy_sol.sum()
    f['risk_creator_sold']=combined[creator].groupby('mint').sell_sol.sum()
    f['risk_creator_sell_depth']=f.risk_creator_sold/a.groupby('mint').depth.last()
    launch=c.slot.eq(c.mint.map(cr.slot))
    insiders=c[launch&c.buy].groupby('mint').wallet.apply(set).to_dict()
    curvebuyers=c[c.buy].groupby('mint').wallet.apply(set).to_dict()
    a['launch_wallet']=[w in insiders.get(m,set()) for m,w in zip(a.mint,a.wallet)]
    a['curve_wallet']=[w in curvebuyers.get(m,set()) for m,w in zip(a.mint,a.wallet)]
    for tag in ['launch_wallet','curve_wallet']:
        z=a[a[tag]]
        f['risk_'+tag+'_selling']=z.groupby('mint').sell_sol.sum()/a.groupby('mint').sol.sum()
        f['risk_'+tag+'_net']=z.groupby('mint').signed.sum()/a.groupby('mint').depth.last()
    for d,phase in [(c,'curve'),(a,'amm')]:
        g=d.groupby('mint');w=d.groupby(['mint','wallet']).agg(buy=('buy_sol','sum'),sell=('sell_sol','sum'),bt=('buy_tok','sum'),st=('sell_tok','sum'))
        f[f'risk_{phase}_wash_share']=(2*np.minimum(w.buy,w.sell)).groupby(level=0).sum()/g.sol.sum()
        f[f'risk_{phase}_full_exit_share']=(w.st.ge(w.bt*.95)&w.bt.gt(0)).groupby(level=0).mean()
        sponsors=d.groupby(['mint','fee_payer']).sol.sum()
        share=sponsors/sponsors.groupby(level=0).transform('sum').replace(0,np.nan)
        f[f'risk_{phase}_payer_hhi']=share.pow(2).groupby(level=0).sum()
        f[f'risk_{phase}_payer_wallet_ratio']=g.fee_payer.nunique()/g.wallet.nunique()
        clusters=d.groupby(['mint','slot']).agg(buy=('buy_sol','sum'),sell=('sell_sol','sum'),n=('sol','size'))
        f[f'risk_{phase}_clustered_volume']=(clusters.buy+clusters.sell).where(clusters.n.ge(3),0).groupby(level=0).sum()/g.sol.sum()
        f[f'risk_{phase}_max_sell_slot']=clusters.sell.groupby(level=0).max()/g.sol.sum()
    depthdraw=a.depth/a.groupby('mint').depth.cummax()-1
    f['risk_depth_drawdown']=depthdraw.groupby(a.mint).min()
    early=a[a.ts_rel.lt(15)];late=a[a.ts_rel.ge(45)]
    f['risk_late_sell_accel']=late.groupby('mint').sell_sol.sum()/(early.groupby('mint').sell_sol.sum()+.1)
    f['risk_insider_bundle_interaction']=cr.bundled_buys/1e15*f.risk_launch_wallet_selling
    f['risk_dev_bundle_ratio']=cr.dev_balance/(cr.bundled_buys+1)
    return f.replace([np.inf,-np.inf],np.nan).astype('float32')

"""Complete CPU-only retraining notebook entry point."""
from pathlib import Path
import time,json,hashlib
import numpy as np
import pandas as pd

def run(root=None,output=None,cache=None,model='reach15',risk=False,validate=True,main_margin=.25,main_cap=20):
    begun=time.time()
    if root is None:
        candidates=[Path('/kaggle/input/competitions/memecoins-pump-or-dump'),Path('/kaggle/input/memecoins-pump-or-dump'),Path('data')]
        candidates += list(Path('/kaggle/input').glob('**/train.csv')) if Path('/kaggle/input').exists() else []
        root=next((p.parent if p.name=='train.csv' else p for p in candidates if (p if p.name=='train.csv' else p/'train.csv').exists()))
    root=Path(root);out=Path(output or ('/kaggle/working' if Path('/kaggle/working').exists() else 'artifacts/production'))
    out.mkdir(parents=True,exist_ok=True)
    rows=load_rows(root);sample=pd.read_csv(root/'sample_submission.csv')
    if cache:x=pd.read_parquet(cache).reindex(rows.mint)
    else:x,_,_=build_features(rows,root)
    if risk and not any(c.startswith('risk_') for c in x):
        cr=pd.read_csv(root/'pumpfun_token_creation.csv',low_memory=False).drop_duplicates('mint').set_index('mint')
        rf=[risk_day(root,day,set(g.mint),cr) for day,g in rows.groupby('day',sort=True)]
        x=x.join(pd.concat(rf)).astype('float32')
    train=rows[rows.is_train.eq(1)];test=rows[rows.is_train.eq(0)]
    assert test.day.nunique()==1
    test_start=pd.Timestamp(test.day.iloc[0],tz='UTC').timestamp()
    assert train.mt.lt(test_start-7200).all()
    policies={'submission':(main_margin,main_cap),'early_exit':(.25,3),'balanced':(.25,10),
              'selective':(.5,20),'broad':(.1,10),'growth':(.25,20)}
    records=[]
    if validate:
        for day in sorted(train.day.unique())[-7:]:
            start=pd.Timestamp(day,tz='UTC').timestamp();tr=train[train.mt.lt(start-7200)];v=train[train.day.eq(day)]
            ev,_=predict_ev(x.loc[tr.mint],tr,x.loc[v.mint],model)
            for name,(margin,cap) in policies.items():records.append(dict(policy=name,day=day,**summary(v,decide(ev,margin,cap))))
            print(day,records[-len(policies)],flush=True)
        pd.DataFrame(records).to_csv(out/'walk_forward.csv',index=False)
    ev,prob=predict_ev(x.loc[train.mint],train,x.loc[test.mint],model)
    # Fixed model and threshold: batch removal cannot change an earlier prediction.
    short_ev,_=predict_ev(x.loc[train.mint],train,x.loc[test.mint.iloc[:5]],model)
    np.testing.assert_allclose(short_ev,ev[:5],rtol=1e-7,atol=1e-7)
    for name,(margin,cap) in policies.items():
        tp=decide(ev,margin,cap)
        sub=sample[['mint']].merge(pd.DataFrame({'mint':test.mint,'tp':tp}),on='mint',validate='one_to_one')
        validate_submission(sub,sample);sub.to_csv(out/(name+'.csv'),index=False)
    diagnostics=pd.DataFrame(ev,columns=[f'ev_{t:g}' for t in LEVELS]);diagnostics['mint']=test.mint.to_numpy()
    diagnostics.to_csv(out/'prediction_diagnostics.csv',index=False)
    report=dict(model=model,risk_features=risk,features=len(x.columns),train_tokens=len(train),test_tokens=len(test),
                test_day=str(test.day.iloc[0]),buy_counts={name:int(pd.read_csv(out/(name+'.csv')).tp.gt(0).sum()) for name in policies},
                test_batch_invariance=True,policies=policies,runtime_seconds=time.time()-begun,
                source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if '__file__' in globals() else 'embedded-notebook',
                submission_sha256=hashlib.sha256((out/'submission.csv').read_bytes()).hexdigest())
    (out/'run_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
    return report

run(model='reach15',risk=True,main_margin=0.1,main_cap=10.0)
```


# honest_cpu_baseline

## markdown
# Memecoins: honest CPU payoff baseline

Token-local features, LightGBM payoff regression at TP 3/5/10, past-only threshold calibration and seven-day walk-forward validation with a two-hour embargo.

Models are trained from scratch on the attached competition data. CPU only, no network calls, no embedded fitted weights. If the outer validation gate fails, the exported trading policy skips all tokens. This is an operational fallback, not evidence of a profitable model.

Official data/rules: https://www.kaggle.com/competitions/memecoins-pump-or-dump
Starter notebooks by Parrot Explorator were reviewed for the data contract; this pipeline is independently implemented.


## code (trimmed)
```
"""CPU-only, offline training pipeline for Memecoins: Pump or Dump?.

Every feature is token-local. Thresholds are fitted on past calibration data,
never on test scores. No pretrained weights or token outcome lookups.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WSOL = "So11111111111111111111111111111111111111112"
LEVELS = np.array([3.0, 5.0, 10.0])
GAP = 7200
MODEL_PARAMS = dict(n_estimators=220, learning_rate=0.04, num_leaves=15,
                    min_child_samples=100, reg_lambda=10.0, verbosity=-1,
                    n_jobs=4, random_state=42, deterministic=True,
                    force_col_wise=True)


def payoff(tp, max_x, final_x):
    tp = np.asarray(tp, dtype=float)
    return np.where(tp == 0, 0.0, np.where(np.asarray(max_x) >= tp,
                    tp - 1.3, np.maximum(np.asarray(final_x) - 1.3, -1.0)))


def validate_submission(sub, sample):
    if list(sub.columns) != ["mint", "tp"]:
        raise ValueError("Submission must have exactly mint,tp columns")
    if sub.mint.isna().any() or sub.mint.duplicated().any():
        raise ValueError("Missing or duplicate mint")
    if len(sub) != len(sample) or sub.mint.tolist() != sample.mint.tolist():
        raise ValueError("Token IDs/order must match sample submission")
    values = sub.tp.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not ((values == 0) | ((values >= 3) & (values <= 100))).all():
        raise ValueError("tp must be 0 or in [3,100], finite")


def locate_data(explicit=None):
    if explicit:
        path = Path(explicit)
        if not (path / "train.csv").exists():
            raise FileNotFoundError(path / "train.csv")
        return path
    local = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    candidates = [Path("/kaggle/input/competitions/memecoins-pump-or-dump"),
                  Path("/kaggle/input/memecoins-pump-or-dump"), local / "data" / "raw"]
    for path in candidates:
        if (path / "train.csv").exists():
            return path
    # Handles changes in Kaggle mount layout, without network access.
    if Path("/kaggle/input").exists():
        for train in Path("/kaggle/input").glob("**/train.csv"):
            if (train.parent / "pfamm_migrations.csv").exists():
                return train.parent
    raise FileNotFoundError("Competition data directory not found")


def tape_path(data, day, table):
    for path in [data / f"day_{day}_{table}.parquet", data / "trades" / f"day={day}" / f"{table}.parquet"]:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing tape for {day}, {table}")


def read_tape(path, columns):
    available = set(pq.ParquetFile(path).schema_arrow.names)
    missing = set(columns) - available
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")
    return pd.read_parquet(path, columns=columns)


def ratio(a, b):
    return a / b.where(b.abs() > 1e-12)


def aggregate_tapes(curve, amm):
    """Aggregate only the given token's own pre-snapshot rows.

    File order is already chain order. Never deduplicate by transaction ID:
    multiple real swaps can occur inside one transaction.
    """
    if curve.ts_rel.gt(60).any() or amm.ts_rel.gt(60).any() or amm.ts_rel.lt(0).any():
        raise ValueError("Trade tape extends outside decision window")
    if not amm.quote_token.eq(WSOL).all() or amm.base_token.eq(WSOL).any():
        raise ValueError("Unexpected AMM orientation; review normalization before proceeding")
    if not amm.direction.isin(["B", "S"]).all():
        raise ValueError("Unknown AMM direction")
    c = curve.loc[curve.failed.eq(0)].copy()
    if not c.direction.isin(["buy", "sell"]).all():
        raise ValueError("Unknown curve direction")
    c["buy_sol"] = c.sol.where(c.direction.eq("buy"), 0)
    cg = c.groupby("mint", sort=False)
    f = cg.agg(n_curve=("sol", "size"), curve_volume=("sol", "sum"),
               curve_buy_volume=("buy_sol", "sum"), curve_wallets=("wallet", "nunique"),
               curve_start=("ts_rel", "min"), curve_end=("ts_rel", "max"))
    f["n_failed"] = curve.loc[curve.failed.ne(0)].groupby("mint").size()
    f["curve_duration"] = f.curve_end - f.curve_start
    f["curve_buy_share"] = ratio(f.curve_buy_volume, f.curve_volume)
    f["curve_recent_volume"] = c.loc[c.ts_rel.ge(-600)].groupby("mint").sol.sum()
    f["curve_recent_share"] = ratio(f.curve_recent_volume, f.curve_volume)
    a = amm.copy()
    a["buy_sol"] = a.sol.where(a.direction.eq("B"), 0)
    a["sponsored"] = a.fee_payer.ne(a.signing_wallet).astype(float)
    # Positive prices only; invalid prices must not become extrema.
    if a.new_price.le(0).any() or not np.isfinite(a.new_price).all():
        raise ValueError("Invalid AMM price")
    ag = a.groupby("mint", sort=False)
    af = ag.agg(n_pool=("sol", "size"), pool_volume=("sol", "sum"),
                pool_buy_volume=("buy_sol", "sum"), pool_wallets=("signing_wallet", "nunique"),
                price_first=("new_price", "first"), price_last=("new_price", "last"),
                price_min=("new_price", "min"), price_max=("new_price", "max"),
                depth_first=("pool_quote_token_reserves_after", "first"),
                depth_last=("pool_quote_token_reserves_after", "last"),
                sponsored_share=("sponsored", "mean"))
    af["pool_buy_share"] = ratio(af.pool_buy_volume, af.pool_volume)
    af["price_return"] = ratio(af.price_last, af.price_first)
    af["price_drawdown"] = ratio(af.price_last, af.price_max)
    af["price_range"] = ratio(af.price_max, af.price_min)
    af["depth_change"] = ratio(af.depth_last, af.depth_first)
    af["depth_sol"] = af.depth_last / 1e9
    wallet_volume = a.groupby(["mint", "signing_wallet"]).sol.sum()
    af["top_wallet_share"] = ratio(wallet_volume.groupby(level=0).max(), af.pool_volume)
    for label, lo, hi in [("early", 0, 15), ("middle", 15, 30), ("late", 30, 61)]:
        w = a.loc[a.ts_rel.ge(lo) & a.ts_rel.lt(hi)]
        g = w.groupby("mint")
        af[f"{label}_volume"] = g.sol.sum()
        af[f"{label}_trades"] = g.size()
        af[f"{label}_buy_share"] = ratio(g.buy_sol.sum(), g.sol.sum())
    af["volume_momentum"] = ratio(af.late_volume, af.early_volume)
    # Raw price units are not needed; keep shape, not accidental scale.
    af = af.drop(columns=["price_first", "price_last", "price_min", "price_max", "depth_first", "depth_last"])
    return f.join(af, how="outer").rename_axis("mint").reset_index()


def load_features(data):
    train = pd.read_csv(data / "train.csv").rename(columns={"finalx": "final_x"})
    test = pd.read_csv(data / "test.csv")
    sample = pd.read_csv(data / "sample_submission.csv")
    for frame in [train, test]:
        if frame.mint.isna().any() or frame.mint.duplicated().any():
            raise ValueError("Invalid token universe")
        frame["day"] = pd.to_datetime(frame.mt, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    if set(train.mint) & set(test.mint) or set(test.mint) != set(sample.mint):
        raise ValueError("Train/test/sample token mismatch")
    if not np.isfinite(train[["max_x", "final_x"]].to_numpy()).all():
        raise ValueError("Missing or invalid labels")
    test_start = pd.Timestamp(test.day.min(), tz="UTC").timestamp()
    if train.mt.max() > test_start - GAP:
        raise ValueError("Training labels violate two-hour test embargo")
    creation_cols = ["mint", "created_ts", "dev_balance", "bundled_buys", "bundle_size", "bundled_buys_count"]
    creation = pd.read_csv(data / "pumpfun_token_creation.csv", usecols=creation_cols)
    if creation.mint.duplicated().any():
        raise ValueError("Duplicate launch metadata; review before merging")
    parts = []
    curve_cols = ["mint", "failed", "ts_rel", "sol", "wallet", "direction"]
    amm_cols = ["mint", "ts_rel", "sol", "signing_wallet", "fee_payer", "direction", "base_token", "quote_token",
                "new_price", "pool_quote_token_reserves_after"]
    for day in sorted(set(train.day) | set(test.day)):
        print(f"Features: {day}", flush=True)
        c = read_tape(tape_path(data, day, "pumpfun_all_swaps"), curve_cols)
        a = read_tape(tape_path(data, day, "pumpswap_all_swaps"), amm_cols)
        # Filter universe before aggregating; unrelated tokens never affect features.
        wanted = set(train.loc[train.day.eq(day), "mint"]) | set(test.loc[test.day.eq(day), "mint"])
        c = c.loc[c.mint.isin(wanted)]
        a = a.loc[a.mint.isin(wanted)]
        parts.append(aggregate_tapes(c, a))
        del c, a
        gc.collect()
    features = pd.concat(parts, ignore_index=True)
    if features.mint.duplicated().any():
        raise ValueError("Tokens unexpectedly occur in multiple partitions")

    def prepare(frame):
        out = frame.merge(creation, on="mint", how="left", validate="one_to_one")
        out = out.merge(features, on="mint", how="left", validate="one_to_one")
        if out.created_ts.isna().any() or out.n_pool.isna().any():
            raise ValueError("Missing launch metadata or AMM trades")
        out["age_s"] = out.mt - out.created_ts
        if out.age_s.lt(0).any():
            raise ValueError("Creation after migration")
        out = out.drop(columns=["created_ts"])
        return out.replace([np.inf, -np.inf], np.nan).sort_values("mt", kind="stable").reset_index(drop=True)

    tr, te = prepare(train), prepare(test)
    columns = [c for c in te.columns if c not in ["mint", "mt", "day"]]
    return tr, te, sample, columns


def fit_models(train, columns):
    models = []
    x = train[columns].astype(float)
    for level in LEVELS:
        y = payoff(np.full(len(train), level), train.max_x, train.final_x)
        models.append(lgb.LGBMRegressor(**MODEL_PARAMS).fit(x, y))
    return models


def predict_values(models, frame, columns):
    return np.column_stack([model.predict(frame[columns].astype(float)) for model in models])


def decisions(values, threshold):
    best = values.argmax(axis=1)
    expected = values[np.arange(len(values)), best]
    return np.where(expected > threshold, LEVELS[best], 0.0)


def calibrate(train, columns):
    days = sorted(train.day.unique())
    if len(days) < 12:
        return float("inf"), {"reason": "insufficient history"}
    calibration_days = days[-5:]
    boundary = pd.Timestamp(calibration_days[0], tz="UTC").timestamp()
    old = train.loc[train.mt.le(boundary - GAP)]
    cal = train.loc[train.day.isin(calibration_days)]
    values = predict_values(fit_models(old, columns), cal, columns)
    candidates = []
    # These thresholds are fixed a priori. No test quantiles/ranks/top-N rules.
    for threshold in [0.0, 0.1, 0.25, 0.5, 1.0]:
        tp = decisions(values, threshold)
        pnl = payoff(tp, cal.max_x, cal.final_x)
        daily = pd.Series(pnl).groupby(cal.day.reset_index(drop=True)).sum()
        takes = int((tp > 0).sum())
        candidates.append({"threshold": threshold, "pnl": float(pnl.sum()), "takes": takes,
                           "positive_days": int(daily.gt(0).sum()), "worst_day": float(daily.min())})
    eligible = [c for c in candidates if c["takes"] >= 15 and c["pnl"] > 0 and c["positive_days"] >= 3]
    if not eligible:
        return float("inf"), {"reason": "no profitable past calibration policy", "candidates": candidates}
    best = max(eligible, key=lambda c: c["pnl"])
    return best["threshold"], {"selected": best, "candidates": candidates}


def walk_forward(train, columns):
    rows, details = [], {}
    for day in sorted(train.day.unique())[-7:]:
        boundary = pd.Timestamp(day, tz="UTC").timestamp()
        old = train.loc[train.mt.le(boundary - GAP)]
        val = train.loc[train.day.eq(day)].reset_index(drop=True)
        threshold, detail = calibrate(old, columns)
        values = predict_values(fit_models(old, columns), val, columns)
        tp = decisions(values, threshold)
        pnl = payoff(tp, val.max_x, val.final_x)
        takes = int((tp > 0).sum())
        rows.append({"day": day, "tokens": len(val), "takes": takes,
                     "hits": int(((tp > 0) & (val.max_x.to_numpy() >= tp)).sum()),
                     "pnl": float(pnl.sum()), "pnl_per_take": float(pnl.sum() / max(takes, 1)),
                     "threshold": threshold if np.isfinite(threshold) else None})
        details[day] = detail
        print(f"Walk-forward: {rows[-1]}", flush=True)
    return pd.DataFrame(rows), details


def run(data=None, output=None):
    started = time.perf_counter()
    data = locate_data(data)
    root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    output = Path(output) if output else (Path("/kaggle/working") if Path("/kaggle/working").exists() else root / "submissions")
    output.mkdir(parents=True, exist_ok=True)
    report = output / "reports"
    report.mkdir(exist_ok=True)
    train, test, sample, columns = load_features(data)
    print(f"Train={len(train)}, test={len(test)}, features={len(columns)}", flush=True)
    train.to_parquet(report / "train_features.parquet", index=False)
    test.to_parquet(report / "test_features.parquet", index=False)
    wf, details = walk_forward(train, columns)
    wf.to_csv(report / "walk_forward.csv", index=False)
    threshold, calibration = calibrate(train, columns)
    models = fit_models(train, columns)
    values = predict_values(models, test, columns)
    tp = decisions(values, threshold)
    # Verify per-token independence of test inference.
    cut = max(1, len(test) // 2)
    subset = decisions(predict_values(models, test.iloc[:cut], columns), threshold)
    if not np.array_equal(tp[:cut], subset):
        raise AssertionError("Predictions depend on future test rows")
    # Honest operational gate: do not deploy a policy with weak outer validation.
    deploy = bool(wf.pnl.sum() > 0 and wf.pnl.gt(0).sum() >= 4 and wf.takes.sum() >= 20)
    candidate = pd.DataFrame({"mint": test.mint, "tp": tp})
    candidate = sample[["mint"]].merge(candidate, on="mint", validate="one_to_one")
    validate_submission(candidate, sample)
    candidate.to_csv(output / "candidate.csv", index=False)
    sub = candidate.copy()
    if not deploy:
        sub["tp"] = 0.0
    validate_submission(sub, sample)
    sub.to_csv(output / "submission.csv", index=False)
    importance = pd.DataFrame({"feature": columns, "importance": np.mean([m.feature_importances_ for m in models], axis=0)})
    importance.sort_values("importance", ascending=False).to_csv(report / "feature_importance.csv", index=False)
    summary = {"data": str(data), "train_tokens": len(train), "test_tokens": len(test), "features": columns,
               "train_days": [train.day.min(), train.day.max()], "test_days": sorted(test.day.unique()),
               "levels": LEVELS.tolist(), "gap_seconds": GAP, "model_params": MODEL_PARAMS,
               "walk_forward_pnl": float(wf.pnl.sum()), "walk_forward_positive_days": int(wf.pnl.gt(0).sum()),
               "walk_forward_takes": int(wf.takes.sum()), "walk_forward_worst_day": float(wf.pnl.min()),
               "deploy_model": deploy, "candidate_takes": int(candidate.tp.gt(0).sum()),
               "submission_takes": int(sub.tp.gt(0).sum()), "calibration": calibration,
               "fold_calibration": details, "runtime_seconds": time.perf_counter() - started}
    (report / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(wf.to_string(index=False), flush=True)
    print(f"Total PnL={wf.pnl.sum():+.4f}; deploy={deploy}; submission takes={sub.tp.gt(0).sum()}", flush=True)
    print(f"Wrote {output / 'submission.csv'} in {summary['runtime_seconds']:.1f}s", flush=True)
    return summary


summary = run()
print(json.dumps({k: v for k, v in summary.items() if k != 'fold_calibration'}, indent=2))
```


# jamble_predictions6

## markdown


## code (trimmed)
```
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')
import gc
import logging
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
 
import numpy as np
import pandas as pd
 
warnings.filterwarnings("ignore")
 
try:  # LightGBM 
    import lightgbm as lgb
 
    HAS_LGB = True
except Exception:  
    lgb = None
    HAS_LGB = False
 
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
 
try:
    import matplotlib
 
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    HAS_MPL = True
except Exception:  # pragma: no cover
    plt = None
    HAS_MPL = False
 
 
class Config:
    """All tunable settings in one place."""
 
    SEED = 20261002
    N_JOBS = max(1, min(4, os.cpu_count() or 1))
 
  
    TRAIN_PATH = "/kaggle/input/competitions/memecoins-pump-or-dump/train.csv"
    TEST_PATH = "/kaggle/input/competitions/memecoins-pump-or-dump/test.csv"
 
    
    DATA_DIRS = (
        "/kaggle/input/competitions/memecoins-pump-or-dump",
        "/kaggle/input/memecoins-pump-or-dump",
        "/kaggle/input",
        "data",
        ".",
    )
    OUTPUT_DIR = "/kaggle/working"
    EDA_DIRNAME = "eda"
 
    # Task constants
    WSOL = "So11111111111111111111111111111111111111112"
    COST = 0.3
    LABEL_WINDOW = 3600          # seconds until a token outcome is resolved
    HISTORY_LAG = 7200           # train/test gap: last two hours are not in train
    TP_MIN, TP_MAX = 3.0, 100.0
 
    # Take-profit levels the model reasons about 
    LEVELS = (3.0, 4.0, 5.0, 7.0, 10.0, 15.0)
 
    # Feature engineering
    TOP_WALLETS = 15             
    USE_WALLET_REPUTATION = True
    MAX_FEATURES = 90
    CORR_DROP_THRESHOLD = 0.98
 
    # Validation / modelling
    OOF_DAYS = 7
    MIN_TRAIN_ROWS = 3000
    N_ESTIMATORS = 220
    FINAL_SEEDS = (0, 17)
    MIN_EV_GRID = (0.10, 0.20, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00)
    MIN_OOF_TRADES = 10
    RISK_AVERSION = 0.25         
    ALLOW_NEGATIVE_OOF_POLICY = False
    DEFAULT_MIN_EV = 0.50
 
    # Runtime guards 
    TIME_BUDGET_SEC = 2700
    SKIP_EDA_AFTER_SEC = 1500
    SKIP_CV_AFTER_SEC = 1800
 
    RUN_EDA = True
    EDA_SAMPLE = 40000
 
 
CFG = Config()
START_TIME = time.time()
 
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
LOG = logging.getLogger("pumpfun")
for _noisy in ("matplotlib", "PIL"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
 
 
def elapsed():
    return time.time() - START_TIME
 
 
def stage(msg):
    LOG.info("[%6.1fs] %s", elapsed(), msg)
 
 
# %% Generic utilities
def to_num(s, default=np.nan):
    """Coerce to numeric float and replace inf with NaN; optionally fill."""
    out = pd.to_numeric(s, errors="coerce").astype("float64")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.fillna(default) if not (isinstance(default, float) and np.isnan(default)) else out
 
 
def safe_div(a, b, eps=1e-9):
    return a / (b + eps)
 
 
def get_col(df, name, default=0.0):
    """Return a column as a Series, or a constant Series if it is missing."""
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)
 
 
def str_col(df, name):
    return get_col(df, name, "").fillna("").astype(str)
 
 
def downcast(df):
    """Reduce memory of a frame: float64 -> float32, int64 -> smallest int where safe."""
    for c in df.columns:
        dt = df[c].dtype
        if dt == np.float64:
            df[c] = df[c].astype(np.float32)
    return df
 
 
def find_data_dir():
    """Locate the folder that contains train.csv, test.csv and sample_submission.csv."""
    tr, te = Path(CFG.TRAIN_PATH), Path(CFG.TEST_PATH)
    if tr.is_file() and te.is_file() and tr.parent == te.parent:
        return tr.parent
    if tr.is_file() and te.is_file():
        LOG.warning("train.csv and test.csv are in different folders; using the train.csv folder")
        return tr.parent
    seen = []
    for cand in CFG.DATA_DIRS:
        p = Path(cand)
        if not p.exists():
            continue
        if (p / "train.csv").exists() and (p / "test.csv").exists():
            return p
        seen.append(p)
    for base in seen:  
        try:
            for hit in base.rglob("train.csv"):
                if (hit.parent / "test.csv").exists():
                    return hit.parent
        except Exception:
            continue
    raise FileNotFoundError(
        "Could not find train.csv and test.csv. Searched: " + ", ".join(CFG.DATA_DIRS)
        + ". Attach the competition data to the notebook."
    )
 
 
def output_dir():
    p = Path(CFG.OUTPUT_DIR)
    if not p.exists():
        p = Path(".")
    return p
 
 
def read_csv_safe(path, usecols=None, mint_filter=None, chunksize=400000, **kw):
    """Read a CSV with only the columns that exist; optionally keep only some mints (chunked)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    header = pd.read_csv(path, nrows=0).columns.tolist()
    cols = None if usecols is None else [c for c in usecols if c in header]
    if mint_filter is None or "mint" not in header:
        return pd.read_csv(path, usecols=cols, low_memory=False, **kw)
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False, **kw):
        parts.append(chunk[chunk["mint"].isin(mint_filter)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
 
 
def read_parquet_safe(path, columns):
    """Read selected columns of a parquet file, tolerating missing columns and engines."""
    avail = None
    try:
        import pyarrow.parquet as pq
 
        avail = set(pq.ParquetFile(str(path)).schema.names)
    except Exception:
        avail = None
    try:
        if avail is not None:
            return pd.read_parquet(path, columns=[c for c in columns if c in avail])
        df = pd.read_parquet(path)
        return df[[c for c in columns if c in df.columns]]
    except Exception as exc:
        LOG.warning("Could not read %s (%s)", Path(path).name, exc)
        return pd.DataFrame()
 
 
def tape_map(root, key):
    """Map 'YYYY-MM-DD' -> parquet path, for flattened (day_*) and folder (day=*) layouts."""
    out = {}
    for p in Path(root).rglob("*.parquet"):
        s = str(p)
        if key not in s:
            continue
        m = re.search(r"day[=_-](\d{4}-\d{2}-\d{2})", s)
        if m:
            out[m.group(1)] = p
    return out
 
 
# %% Data loading and validation
def load_core_tables(root):
    """Load train/test/sample_submission with type checks. Returns (train, test, sample)."""
    train = pd.read_csv(root / "train.csv", low_memory=False)
    test = pd.read_csv(root / "test.csv", low_memory=False)
    sample_path = root / "sample_submission.csv"
    sample = pd.read_csv(sample_path, low_memory=False) if sample_path.exists() else None
 
    # The competition files name the final multiple 'final_x'; accept common variants.
    aliases = {"final_x": "finalx", "finalX": "finalx", "final_multiple": "finalx", "maxx": "max_x", "max_X": "max_x"}
    train.rename(columns={k: v for k, v in aliases.items() if k in train.columns and v not in train.columns}, inplace=True)
    for name, df in (("train", train), ("test", test)):
        if df.empty:
            raise ValueError(f"{name}.csv is empty")
        if "mint" not in df.columns or "mt" not in df.columns:
            raise ValueError(f"{name}.csv must contain 'mint' and 'mt' columns; got {list(df.columns)[:12]}")
    for col in ("max_x", "finalx"):
        if col not in train.columns:
            raise ValueError(f"train.csv is missing label column '{col}'")
 
    for df in (train, test):
        df["mint"] = df["mint"].astype(str)
        df["mt"] = to_num(df["mt"])
        if df["mt"].max() > 1e11:  # milliseconds -> seconds
            df["mt"] = df["mt"] / 1000.0
        df.dropna(subset=["mt"], inplace=True)
        df.drop_duplicates("mint", inplace=True)
        if "day" not in df.columns:
            df["day"] = pd.to_datetime(df["mt"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
        df["day"] = df["day"].astype(str).str[:10]
        for c in ("pre_total", "pre_failed", "entry"):
            if c in df.columns:
                df[c] = to_num(df[c])
        df.reset_index(drop=True, inplace=True)
 
    train["max_x"] = to_num(train["max_x"]).clip(lower=0, upper=1000)
    train["finalx"] = to_num(train["finalx"]).clip(lower=0, upper=1000)
    bad = train["max_x"].isna() | train["finalx"].isna()
    if bad.any():
        LOG.warning("Dropping %d training rows with invalid labels", int(bad.sum()))
        train = train.loc[~bad].reset_index(drop=True)
    # max_x can never be below the realised final multiple of the sustained maximum by construction;
    # keep the labels as given and only guard against obviously inconsistent rows.
    if sample is None:
        sample = pd.DataFrame({"mint": test["mint"].values, "tp": 0.0})
    else:
        sample["mint"] = sample["mint"].astype(str)
    return train, test, sample
 
 
def write_submission(sample, tp_by_mint, path):
    """Write mint,tp in the exact order of sample_submission.csv and validate the file."""
    sub = sample[["mint"]].drop_duplicates("mint").copy()
    tp = sub["mint"].map(tp_by_mint) if tp_by_mint is not None else pd.Series(0.0, index=sub.index)
    tp = pd.to_numeric(tp, errors="coerce").fillna(0.0).astype(float)
    tp = tp.where((tp == 0) | ((tp >= CFG.TP_MIN) & (tp <= CFG.TP_MAX)), 0.0)
    sub["tp"] = tp.round(3)
    text = ["mint,tp"] + [f"{m},{format(float(v), '.6g')}" for m, v in zip(sub["mint"], sub["tp"])]
    tmp = Path(str(path) + ".tmp")
    tmp.write_text("\n".join(text) + "\n")
    os.replace(tmp, path)
    return validate_submission(path, sample)
 
 
def validate_submission(path, sample):
    chk = pd.read_csv(path)
    assert list(chk.columns) == ["mint", "tp"], "columns must be exactly mint,tp"
    assert len(chk) == sample["mint"].nunique(), "row count differs from sample_submission"
    assert chk["mint"].is_unique, "duplicate mints"
    assert set(chk["mint"]) == set(sample["mint"]), "mint set differs from sample_submission"
    assert chk["tp"].notna().all(), "NaN in tp"
    ok = (chk["tp"] == 0) | ((chk["tp"] >= CFG.TP_MIN) & (chk["tp"] <= CFG.TP_MAX))
    assert ok.all(), "tp outside {0} U [3, 100]"
    return chk
 
 
# %% Feature engineering: shared helpers
def wallet_concentration(d, wallet_col, prefix, weight_col="sol"):
    """Per-mint concentration of volume across wallets: top1/top3 share and HHI."""
    cols = ["mint", wallet_col, weight_col]
    if d.empty or any(c not in d.columns for c in cols):
        return pd.DataFrame(columns=["mint"])
    q = d[cols].copy()
    q = q[q[wallet_col].notna() & (q[wallet_col] != "")]
    if q.empty:
        return pd.DataFrame(columns=["mint"])
    q = q.groupby(["mint", wallet_col], sort=False)[weight_col].sum().reset_index()
    q = q.sort_values(["mint", weight_col], ascending=[True, False])
    q["rk"] = q.groupby("mint", sort=False).cumcount()
    g = q.groupby("mint", sort=False)[weight_col]
    out = pd.concat(
        [
            g.sum().rename("vol"),
            g.max().rename("top1"),
            q[q.rk < 3].groupby("mint", sort=False)[weight_col].sum().rename("top3"),
            q.assign(_sq=q[weight_col] ** 2).groupby("mint", sort=False)["_sq"].sum().rename("sq"),
        ],
        axis=1,
    ).reset_index()
    res = pd.DataFrame({"mint": out["mint"]})
    res[f"{prefix}_top1_share"] = safe_div(out["top1"], out["vol"])
    res[f"{prefix}_top3_share"] = safe_div(out["top3"], out["vol"])
    res[f"{prefix}_hhi"] = safe_div(out["sq"], out["vol"] ** 2)
    return res
 
 
def slot_features(d, prefix):
    """Clustering of trades inside the same slot: bots and bundles arrive together."""
    if d.empty or "slot" not in d.columns:
        return pd.DataFrame(columns=["mint"])
    z = d.groupby(["mint", "slot"], sort=False).size().rename("n").reset_index()
    z["clustered"] = np.where(z["n"] > 1, z["n"], 0)
    z["is_cluster"] = (z["n"] > 1).astype(np.int32)
    out = z.groupby("mint", sort=False).agg(
        slot_max=("n", "max"), clusters=("is_cluster", "sum"), clustered_trades=("clustered", "sum"), slots=("n", "size")
    ).reset_index()
    out = out.rename(columns={c: f"{prefix}_{c}" for c in out.columns if c != "mint"})
    return out
 
 
def roundtrip_wallets(d, buy_col, prefix):
    """Count wallets that both bought and sold within the window (flippers, not holders)."""
    if d.empty or "wallet" not in d.columns:
        return pd.DataFrame(columns=["mint"])
    w = d.groupby(["mint", "wallet"], sort=False).agg(n=("mint", "size"), buys=(buy_col, "sum")).reset_index()
    w["rt"] = ((w["buys"] > 0) & (w["n"] - w["buys"] > 0)).astype(np.int32)
    return w.groupby("mint", sort=False).agg(**{f"{prefix}_roundtrip_wallets": ("rt", "sum")}).reset_index()
 
 
def merge_all(frames):
    frames = [f for f in frames if f is not None and not f.empty and "mint" in f.columns]
    if not frames:
        return pd.DataFrame(columns=["mint"])
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="mint", how="outer")
    return out
 
 
# %% Feature engineering: bonding-curve tape
CURVE_COLS = [
    "mint", "ts_rel", "direction", "failed", "sol", "tok", "new_price", "wallet", "signing_wallet",
    "fee_payer", "slot", "provided_gas_fee", "fee", "consumed_gas", "min_amount_out", "max_amount_in",
]
 
 
def curve_features(d):
    """Features from the pre-migration bonding-curve tape of one day (executed and failed trades)."""
    if d is None or d.empty or "mint" not in d.columns:
        return pd.DataFrame(columns=["mint"])
    d = d.copy()
    for c in ("ts_rel", "failed", "sol", "tok", "new_price", "provided_gas_fee", "fee", "consumed_gas",
              "min_amount_out", "max_amount_in"):
        d[c] = to_num(get_col(d, c, 0.0), 0.0)
    wallet = str_col(d, "wallet")
    d["wallet"] = wallet.where(wallet != "", str_col(d, "signing_wallet"))
    d["_buy"] = str_col(d, "direction").str.lower().eq("buy")
    d = d[d["ts_rel"] <= 0]
    ex = d[d["failed"] == 0].copy()
    fl = d[d["failed"] != 0].copy()
    parts = []
 
    if not ex.empty:
        sort_cols = ["mint", "ts_rel"] + (["slot"] if "slot" in ex.columns else [])
        ex = ex.sort_values(sort_cols, kind="mergesort")
        ex["_buy_sol"] = ex["sol"] * ex["_buy"]
        ex["_sell_sol"] = ex["sol"] * (~ex["_buy"])
        for secs in (600, 120, 30):
            m = ex["ts_rel"] >= -secs
            ex[f"_l{secs}_sol"] = ex["sol"] * m
            ex[f"_l{secs}_n"] = m.astype(np.int32)
        ex["_mismatch"] = (str_col(ex, "signing_wallet") != str_col(ex, "fee_payer")).astype(np.int8) if "fee_payer" in ex.columns else 0
        ex["_sell_n"] = (~ex["_buy"]).astype(np.int32)
        g = ex.groupby("mint", sort=False)
        o = g.agg(
            c_n=("mint", "size"), c_wallets=("wallet", "nunique"), c_sol=("sol", "sum"), c_sol_max=("sol", "max"),
            c_sol_med=("sol", "median"), c_buy_sol=("_buy_sol", "sum"), c_buy_sol_max=("_buy_sol", "max"),
            c_sell_sol=("_sell_sol", "sum"), c_sell_n=("_sell_n", "sum"), c_ts_first=("ts_rel", "min"),
            c_price_first=("new_price", "first"), c_price_last=("new_price", "last"), c_price_min=("new_price", "min"),
            c_price_max=("new_price", "max"), c_l600_sol=("_l600_sol", "sum"), c_l120_sol=("_l120_sol", "sum"),
            c_l30_sol=("_l30_sol", "sum"), c_l600_n=("_l600_n", "sum"), c_l120_n=("_l120_n", "sum"),
            c_l30_n=("_l30_n", "sum"), c_gas_mean=("provided_gas_fee", "mean"), c_fee_mean=("fee", "mean"),
            c_cu_mean=("consumed_gas", "mean"), c_fee_mismatch=("_mismatch", "mean"),
        ).reset_index()
        o["c_buy_share"] = safe_div(o["c_buy_sol"], o["c_sol"])
        o["c_net_buy_share"] = safe_div(o["c_buy_sol"] - o["c_sell_sol"], o["c_sol"])
        o["c_sell_n_share"] = safe_div(o["c_sell_n"], o["c_n"])
        o["c_duration"] = (-o["c_ts_first"]).clip(lower=0)
        o["c_trades_per_wallet"] = safe_div(o["c_n"], o["c_wallets"])
        for secs in (600, 120, 30):
            o[f"c_l{secs}_vol_share"] = safe_div(o[f"c_l{secs}_sol"], o["c_sol"])
            o[f"c_l{secs}_n_share"] = safe_div(o[f"c_l{secs}_n"], o["c_n"])
        o["c_price_ret"] = safe_div(o["c_price_last"], o["c_price_first"]) - 1
        o["c_peak_drawdown"] = safe_div(o["c_price_last"], o["c_price_max"]) - 1
        o["c_price_position"] = safe_div(o["c_price_last"] - o["c_price_min"], o["c_price_max"] - o["c_price_min"])
        parts += [o, wallet_concentration(ex, "wallet", "c"), slot_features(ex, "c"), roundtrip_wallets(ex, "_buy", "c")]
 
    if not fl.empty:
        fl["_recent60"] = (fl["ts_rel"] >= -60).astype(np.int32)
        fl["_recent600"] = (fl["ts_rel"] >= -600).astype(np.int32)
        fl["_minout_nz"] = (fl["min_amount_out"] > 0).astype(np.int32)
        fl["_maxin_nz"] = (fl["max_amount_in"] > 0).astype(np.int32)
        fl["_buyi"] = fl["_buy"].astype(np.int32)
        f = fl.groupby("mint", sort=False).agg(
            cf_n=("mint", "size"), cf_wallets=("wallet", "nunique"), cf_buy_n=("_buyi", "sum"),
            cf_recent60=("_recent60", "sum"), cf_recent600=("_recent600", "sum"), cf_gas_mean=("provided_gas_fee", "mean"),
            cf_gas_max=("provided_gas_fee", "max"), cf_minout_nz=("_minout_nz", "mean"), cf_maxin_nz=("_maxin_nz", "mean"),
        ).reset_index()
        f["cf_buy_share"] = safe_div(f["cf_buy_n"], f["cf_n"])
        f["cf_recent60_share"] = safe_div(f["cf_recent60"], f["cf_n"])
        parts.append(f)
    return merge_all(parts)
 
 
# %% Feature engineering: PumpSwap first minute
AMM_COLS = [
    "mint", "ts_rel", "direction", "base_token", "sol", "tok", "new_price", "signing_wallet", "fee_payer", "slot",
    "provided_gas_fee", "fee", "pool_base_token_reserves_after", "pool_quote_token_reserves_after", "coin_creator",
    "lp_fee", "protocol_fee", "coin_creator_fees",
]
AMM_WINDOWS = ((0, 15), (15, 30), (30, 61))
 
 
def amm_features(d):
    """First-60-seconds features. Returns (features, top-buyer table for wallet reputation)."""
    empty_buyers = pd.DataFrame(columns=["mint", "wallet", "cur_sol"])
    if d is None or d.empty or "mint" not in d.columns:
        return pd.DataFrame(columns=["mint"]), empty_buyers
    d = d.copy()
    for c in ("ts_rel", "sol", "tok", "new_price", "provided_gas_fee", "fee", "pool_base_token_reserves_after",
              "pool_quote_token_reserves_after", "lp_fee", "protocol_fee", "coin_creator_fees"):
        d[c] = to_num(get_col(d, c, 0.0), 0.0)
    d = d[(d["ts_rel"] >= 0) & (d["ts_rel"] <= 60)].copy()
    if d.empty:
        return pd.DataFrame(columns=["mint"]), empty_buyers
 
    # direction is relative to base_token: when SOL is the base, 'B' means the memecoin is SOLD.
    raw_b = str_col(d, "direction").str.upper().str.startswith("B")
    sol_is_base = str_col(d, "base_token").eq(CFG.WSOL)
    d["_buy"] = np.where(sol_is_base, ~raw_b, raw_b)
    d["wallet"] = str_col(d, "signing_wallet")
    d["_buy_sol"] = d["sol"] * d["_buy"]
    d["_sell_sol"] = d["sol"] * (~d["_buy"])
    d["_mismatch"] = (d["wallet"] != str_col(d, "fee_payer")).astype(np.int8) if "fee_payer" in d.columns else 0
    creator = str_col(d, "coin_creator")
    d["_creator"] = ((d["wallet"] == creator) & (creator != "")).astype(np.int8)
    d["_creator_sell_sol"] = d["sol"] * d["_creator"] * (~d["_buy"])
    d["_creator_buy_sol"] = d["sol"] * d["_creator"] * d["_buy"]
    # SOL-side reserve in SOL units (9 decimals)
    d["_depth"] = np.where(sol_is_base, d["pool_base_token_reserves_after"], d["pool_quote_token_reserves_after"]) / 1e9
    sort_cols = ["mint", "ts_rel"] + (["slot"] if "slot" in d.columns else [])
    d = d.sort_values(sort_cols, kind="mergesort")
    for i, (lo, hi) in enumerate(AMM_WINDOWS):
        m = (d["ts_rel"] >= lo) & (d["ts_rel"] < hi)
        d[f"_w{i}_n"] = m.astype(np.int32)
        d[f"_w{i}_sol"] = d["sol"] * m
        d[f"_w{i}_buy"] = d["sol"] * m * d["_buy"]
 
    agg = dict(
        a_n=("mint", "size"), a_wallets=("wallet", "nunique"), a_sol=("sol", "sum"), a_sol_max=("sol", "max"),
        a_sol_med=("sol", "median"), a_buy_n=("_buy", "sum"), a_buy_sol=("_buy_sol", "sum"),
        a_buy_sol_max=("_buy_sol", "max"), a_sell_sol=("_sell_sol", "sum"), a_price_first=("new_price", "first"),
        a_price_last=("new_price", "last"), a_price_min=("new_price", "min"), a_price_max=("new_price", "max"),
        a_depth_first=("_depth", "first"), a_depth_last=("_depth", "last"), a_depth_min=("_depth", "min"),
        a_depth_max=("_depth", "max"), a_fee_mismatch=("_mismatch", "mean"), a_gas_mean=("provided_gas_fee", "mean"),
        a_gas_max=("provided_gas_fee", "max"), a_lp_fee=("lp_fee", "sum"), a_protocol_fee=("protocol_fee", "sum"),
        a_creator_fees=("coin_creator_fees", "sum"), a_creator_trade_share=("_creator", "mean"),
        a_creator_buy_sol=("_creator_buy_sol", "sum"), a_creator_sell_sol=("_creator_sell_sol", "sum"),
    )
    for i in range(len(AMM_WINDOWS)):
        agg[f"a_w{i}_n"] = (f"_w{i}_n", "sum")
        agg[f"a_w{i}_sol"] = (f"_w{i}_sol", "sum")
        agg[f"a_w{i}_buy"] = (f"_w{i}_buy", "sum")
    o = d.groupby("mint", sort=False).agg(**agg).reset_index()
 
    o["a_sell_n"] = o["a_n"] - o["a_buy_n"]
    o["a_buy_share"] = safe_div(o["a_buy_sol"], o["a_sol"])
    o["a_net_buy_share"] = safe_div(o["a_buy_sol"] - o["a_sell_sol"], o["a_sol"])
    o["a_price_ret"] = safe_div(o["a_price_last"], o["a_price_first"]) - 1
    o["a_peak_drawdown"] = safe_div(o["a_price_last"], o["a_price_max"]) - 1
    o["a_price_range"] = safe_div(o["a_price_max"], o["a_price_min"]) - 1
    o["a_depth_ret"] = safe_div(o["a_depth_last"], o["a_depth_first"]) - 1
    o["a_flow_accel"] = safe_div(o["a_w2_sol"], o["a_w0_sol"]) - 1       # 30-60s volume vs 0-15s volume
    o["a_bp_0_15"] = safe_div(o["a_w0_buy"], o["a_w0_sol"])
    o["a_bp_15_30"] = safe_div(o["a_w1_buy"], o["a_w1_sol"])
    o["a_bp_30_60"] = safe_div(o["a_w2_buy"], o["a_w2_sol"])
    o["a_bp_delta"] = o["a_bp_30_60"] - o["a_bp_0_15"]
    o = o.merge(wallet_concentration(d, "wallet", "a"), on="mint", how="left")
    o = o.merge(slot_features(d, "a"), on="mint", how="left")
    o = o.merge(roundtrip_wallets(d, "_buy", "a"), on="mint", how="left")
 
    buyers = d[d["_buy"] & (d["wallet"] != "")].groupby(["mint", "wallet"], sort=False)["sol"].sum().reset_index(name="cur_sol")
    buyers = buyers.sort_values(["mint", "cur_sol"], ascending=[True, False])
    buyers = buyers[buyers.groupby("mint", sort=False).cumcount() < CFG.TOP_WALLETS]
    return o, buyers
 
 
# %% Feature engineering: per-day tape extraction (memory-bounded)
def extract_tape_features(root, base):
    """Read one day of each tape at a time, keep only that day's tokens, return features + buyers."""
    c_map = tape_map(root, "pumpfun_all_swaps")
    a_map = tape_map(root, "pumpswap_all_swaps")
    stage(f"tape files found: curve={len(c_map)} amm={len(a_map)}")
    feats, buyers_all = [], []
    for day in sorted(base["day"].unique()):
        mints = set(base.loc[base["day"] == day, "mint"])
        z = pd.DataFrame({"mint": list(mints)})
        has_c = has_a = 0
        try:
            if day in c_map:
                c = read_parquet_safe(c_map[day], CURVE_COLS)
                if not c.empty and "mint" in c.columns:
                    c = c[c["mint"].isin(mints)]
                    cf = curve_features(c)
                    if not cf.empty:
                        z = z.merge(cf, on="mint", how="left")
                        has_c = 1
                del c
        except Exception as exc:
            LOG.warning("curve features failed for %s: %s", day, exc)
        try:
            if day in a_map:
                a = read_parquet_safe(a_map[day], AMM_COLS)
                if not a.empty and "mint" in a.columns:
                    a = a[a["mint"].isin(mints)]
                    af, by = amm_features(a)
                    if not af.empty:
                        z = z.merge(af, on="mint", how="left")
                        has_a = 1
                    if not by.empty:
                        buyers_all.append(by)
                del a
        except Exception as exc:
            LOG.warning("amm features failed for %s: %s", day, exc)
        z["has_curve_tape"] = np.int8(has_c)
        z["has_amm_tape"] = np.int8(has_a)
        feats.append(downcast(z))
        gc.collect()
    tape = pd.concat(feats, ignore_index=True) if feats else pd.DataFrame({"mint": base["mint"]})
    buyers = pd.concat(buyers_all, ignore_index=True) if buyers_all else pd.DataFrame(columns=["mint", "wallet", "cur_sol"])
    return tape.drop_duplicates("mint"), buyers
 
 
# %% Feature engineering: launch metadata
CREATION_COLS = [
    "mint", "created_ts", "creator", "name", "symbol", "url", "bundle_size", "gas_used", "amount_of_instructions",
    "amount_of_lookup_reads", "amount_of_lookup_writes", "bundle_structure", "bundled_buys", "bundled_buys_count",
    "dev_balance", "creation_ix_index", "pf_program_index", "direct_pf_invocation", "mayhem_mode", "token_program",
    "is_cashback_enabled",
]
MIGRATION_COLS = ["mint", "mt", "user", "mint_amount", "sol_amount", "pool_migration_fee", "tx_idx"]
 
 
def launch_features(base, creation, migrations):
    """Token-creation and migration metadata plus quantities already present in train/test."""
    x = base[["mint", "mt", "day"]].copy()
    for c in ("pre_total", "pre_failed", "entry"):
        x[c] = base[c].values if c in base.columns else np.nan
    if creation is not None and not creation.empty:
        c = creation.drop_duplicates("mint")
        x = x.merge(c, on="mint", how="left")
    if migrations is not None and not migrations.empty and "mt" in migrations.columns:
        m = migrations.copy()
        m["mt"] = to_num(m["mt"])
        if m["mt"].max() > 1e11:
            m["mt"] = m["mt"] / 1000.0
        m = m.sort_values(["mint", "mt"]).drop_duplicates(["mint", "mt"], keep="last")
        joined = x.merge(m, on=["mint", "mt"], how="left", suffixes=("", "_mig"))
        probe = "sol_amount" if "sol_amount" in joined.columns else None
        if probe is not None and joined[probe].notna().mean() < 0.5:
            # timestamps differ between tables: join on mint only, keeping the latest migration
            LOG.warning("migration join on (mint, mt) matched few rows; joining on mint only")
            joined = x.merge(m.drop_duplicates("mint", keep="last").drop(columns=["mt"]), on="mint", how="left", suffixes=("", "_mig"))
        x = joined
 
    out = x[["mint", "mt", "day", "pre_total", "pre_failed", "entry"]].copy()
    out["fail_ratio"] = safe_div(out["pre_failed"], out["pre_total"] + out["pre_failed"])
    out["log_pre_total"] = np.log1p(out["pre_total"].clip(lower=0))
    out["log_pre_failed"] = np.log1p(out["pre_failed"].clip(lower=0))
    out["log_entry"] = np.log(np.clip(out["entry"], 1e-18, None))
    out["has_creation"] = x["created_ts"].notna().astype(np.int8) if "created_ts" in x.columns else np.int8(0)
 
    if "created_ts" in x.columns:
        age = (x["mt"] - to_num(x["created_ts"])).clip(lower=0)
        out["age_sec"] = age
        out["log_age_sec"] = np.log1p(age)
        out["age_lt_1h"] = (age < 3600).astype(np.int8)
    for col in ("bundle_size", "gas_used", "amount_of_instructions", "amount_of_lookup_reads", "amount_of_lookup_writes",
                "bundled_buys", "bundled_buys_count", "dev_balance", "creation_ix_index", "pf_program_index",
                "direct_pf_invocation", "mayhem_mode", "is_cashback_enabled"):
        if col in x.columns:
            out[col] = to_num(x[col])
    bb = to_num(get_col(x, "bundled_buys", np.nan))
    db = to_num(get_col(x, "dev_balance", np.nan))
    out["bundled_share_supply"] = bb / 1e15      # 1e9 supply * 1e6 decimals
    out["dev_share_supply"] = db / 1e15
    out["insider_overhang"] = out["bundled_share_supply"].fillna(0) + out["dev_share_supply"].fillna(0)
    out["bundle_buy_per_count"] = safe_div(bb, to_num(get_col(x, "bundled_buys_count", np.nan)))
    for col, new, div in (("sol_amount", "migration_sol", 1e9), ("mint_amount", "migration_token", 1e6),
                          ("pool_migration_fee", "migration_fee_sol", 1e9)):
        if col in x.columns:
            out[new] = to_num(x[col]) / div
    if "migration_sol" in out.columns:
        out["log_migration_sol"] = np.log1p(out["migration_sol"].clip(lower=0))
    if "tx_idx" in x.columns:
        out["migration_tx_idx"] = to_num(x["tx_idx"])
    if "creator" in x.columns and "user" in x.columns:
        out["creator_is_migrator"] = (str_col(x, "creator") == str_col(x, "user")).astype(np.int8)
 
    dt = pd.to_datetime(x["mt"], unit="s", utc=True)
    out["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype(np.int8)
 
    for col in ("name", "symbol"):  # text -> numeric descriptors; raw text is never fed to the model
        if col in x.columns:
            s = str_col(x, col)
            out[f"{col}_len"] = s.str.len()
            out[f"{col}_digits"] = s.str.count(r"\d")
            out[f"{col}_upper_share"] = safe_div(s.str.count(r"[A-Z]"), s.str.len())
            out[f"{col}_nonascii"] = s.map(lambda z: sum(ord(ch) > 127 for ch in z))
            out[f"{col}_spaces"] = s.str.count(r"\s")
    if "name" in x.columns and "symbol" in x.columns:
        norm = lambda s: str_col(x, s).str.lower().str.replace("$", "", regex=False)
        out["name_symbol_same"] = (norm("name") == norm("symbol")).astype(np.int8)
    if "url" in x.columns:
        s = str_col(x, "url").str.lower()
        out["url_len"] = s.str.len()
        out["url_ipfs"] = s.str.contains("ipfs", regex=False).astype(np.int8)
        out["url_http"] = s.str.startswith("http").astype(np.int8)
    if "bundle_structure" in x.columns:
        s = str_col(x, "bundle_structure")
        out["bundle_struct_len"] = s.str.len()
        out["bundle_buy_ops"] = s.str.count(r"\d+B")
        out["bundle_transfer_ops"] = s.str.count(r"\d+T:")
        out["bundle_ata_ops"] = s.str.count("ATA")
    if "token_program" in x.columns:
        out["token2022"] = str_col(x, "token_program").str.startswith("TokenzQ").astype(np.int8)
    out["creator"] = str_col(x, "creator") if "creator" in x.columns else ""
    return out
 
 
# %% Feature engineering: causal history (outcome-based reputation and market regime)
def outcome_table(train):
    """Per-token outcome values used by reputation features. Resolved one hour after migration."""
    mx = train["max_x"].values.astype(np.float64)
    fx = train["finalx"].values.astype(np.float64)
    return pd.DataFrame({
        "mint": train["mint"].values,
        "resolve_t": train["mt"].values + CFG.LABEL_WINDOW,
        "one": 1.0,
        "y3": (mx >= 3).astype(np.float64),
        "y5": (mx >= 5).astype(np.float64),
        "y10": (mx >= 10).astype(np.float64),
        "lmx": np.log1p(np.clip(mx, 0, 100)),
        "held": np.maximum(fx - 1.3, -1.0),
    })
 
 
def query_times(x):
    """Information cut-off per token: start of its UTC day minus the train/test gap.
    Test tokens naturally see only labels that ended two hours before their day; applying the
    same cut-off to training rows keeps train and test features identically stale."""
    # Resolution-independent epoch seconds (pandas versions differ in the default datetime unit).
    dt = pd.to_datetime(x["day"], utc=True, errors="coerce")
    day_start = ((dt - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("float64").values
    day_start = np.where(np.isfinite(day_start) & (day_start > 0), day_start, x["mt"].values)
    return day_start - CFG.HISTORY_LAG
 
 
def asof_reputation(queries, hist, key, prefix):
    """Cumulative, strictly causal outcome statistics per key (creator or wallet).
 
    queries: DataFrame[key, qtime, ...]; hist: DataFrame[key, resolve_t, one, y3, y5, y10, lmx, held].
    A history event counts only if its resolve_t <= the query cut-off."""
    vals = ["one", "y3", "y5", "y10", "lmx", "held"]
    h = hist.sort_values([key, "resolve_t"], kind="mergesort").copy()
    h[vals] = h.groupby(key, sort=False)[vals].cumsum()
    q = queries.sort_values("qtime", kind="mergesort")
    h = h.sort_values("resolve_t", kind="mergesort")
    m = pd.merge_asof(q, h[[key, "resolve_t"] + vals], left_on="qtime", right_on="resolve_t", by=key, direction="backward")
    for v in vals:
        m[v] = m[v].fillna(0.0)
    m = m.rename(columns={"one": f"{prefix}_n"})
    n = m[f"{prefix}_n"].values
    for v in ("y3", "y5", "y10", "lmx", "held"):
        m[f"{prefix}_{v}"] = np.where(n > 0, m[v].values / np.maximum(n, 1), np.nan)
    return m
 
 
def add_creator_history(x, train):
    out = x[["mint", "creator", "day", "mt"]].copy()
    out["qtime"] = query_times(x)
    hist = outcome_table(train).merge(x[["mint", "creator"]], on="mint", how="left")
    hist = hist[hist["creator"].fillna("") != ""].rename(columns={"creator": "key"})
    q = out[out["creator"].fillna("") != ""].rename(columns={"creator": "key"})[["mint", "key", "qtime"]]
    if hist.empty or q.empty:
        return pd.DataFrame({"mint": x["mint"]})
    m = asof_reputation(q, hist.drop(columns=["mint"]), "key", "creator")
    cols = ["mint"] + [c for c in m.columns if c.startswith("creator_")]
    return m[cols].drop_duplicates("mint")
 
 
def add_wallet_reputation(x, train, buyers):
    """Weighted outcome history of the first-minute buyers (legal: resolved history only)."""
    if buyers is None or buyers.empty:
        return pd.DataFrame({"mint": x["mint"]})
    q = buyers.merge(x[["mint"]].assign(qtime=query_times(x)), on="mint", how="inner")
    h = buyers.merge(outcome_table(train), on="mint", how="inner").drop(columns=["mint", "cur_sol"])
    if q.empty or h.empty:
        return pd.DataFrame({"mint": x["mint"]})
    codes, _ = pd.factorize(pd.concat([q["wallet"], h["wallet"]], ignore_index=True))
    q["key"], h["key"] = codes[: len(q)], codes[len(q):]
    m = asof_reputation(q[["mint", "key", "qtime", "cur_sol"]], h.drop(columns=["wallet"]), "key", "w")
    m["known"] = (m["w_n"] > 0).astype(np.float64)
    tot = m.groupby("mint")["cur_sol"].transform("sum")
    m["wt"] = np.where(tot > 0, m["cur_sol"] / tot.replace(0, np.nan), 1.0 / m.groupby("mint")["cur_sol"].transform("size"))
    kw = m["wt"] * m["known"]
    res = pd.DataFrame({"mint": m["mint"].values})
    res["_kw"] = kw.values
    res["wallet_cur_n"] = 1.0
    res["wallet_known_n"] = m["known"].values
    res["wallet_known_share"] = m["known"].values
    res["wallet_hist_n_max"] = m["w_n"].values
    for v in ("y3", "y5", "y10", "lmx", "held"):
        res[f"_p_{v}"] = (kw * m[f"w_{v}"].fillna(0.0)).values
    res["_r5_best"] = np.where(m["w_n"].values >= 2, m["w_y5"].fillna(0.0).values, 0.0)
    g = res.groupby("mint", sort=False)
    agg = g.agg(
        wallet_cur_n=("wallet_cur_n", "sum"), wallet_known_n=("wallet_known_n", "sum"),
        wallet_known_share=("wallet_known_share", "mean"), wallet_hist_n_max=("wallet_hist_n_max", "max"),
        wallet_r5_best2=("_r5_best", "max"), _kw=("_kw", "sum"),
        **{f"_p_{v}": (f"_p_{v}", "sum") for v in ("y3", "y5", "y10", "lmx", "held")},
    ).reset_index()
    for v in ("y3", "y5", "y10", "lmx", "held"):
        agg[f"wallet_{v}_wavg"] = np.where(agg["_kw"] > 0, agg[f"_p_{v}"] / agg["_kw"].replace(0, np.nan), np.nan)
    return agg[["mint", "wallet_cur_n", "wallet_known_n", "wallet_known_share", "wallet_hist_n_max", "wallet_r5_best2"]
               + [f"wallet_{v}_wavg" for v in ("y3", "y5", "y10", "lmx", "held")]]
 
 
def add_market_regime(x, train):
    """Recent market regime: activity counts (all tokens, backward-looking) and resolved outcome rates."""
    out = pd.DataFrame({"mint": x["mint"].values})
    t = x["mt"].values.astype(np.int64)
    all_t = np.sort(t)
    for sec, nm in ((21600, "6h"), (86400, "24h")):
        out[f"activity_{nm}"] = (np.searchsorted(all_t, t, side="left") - np.searchsorted(all_t, t - sec, side="left")).astype(np.float32)
 
    o = outcome_table(train).sort_values("resolve_t")
    rt = o["resolve_t"].values
    cs = {c: np.r_[0.0, np.cumsum(o[c].values)] for c in ("one", "y3", "y5", "y10", "lmx", "held")}
    q = query_times(x)
    for sec, nm in ((21600, "6h"), (86400, "24h"), (259200, "3d")):
        r = np.searchsorted(rt, q, side="right")
        l = np.searchsorted(rt, q - sec, side="left")
        n = (r - l).astype(np.float64)
        out[f"mkt_{nm}_n"] = n.astype(np.float32)
        for c, label in (("y3", "r3"), ("y5", "r5"), ("y10", "r10"), ("lmx", "logmax"), ("held", "heldpay")):
            out[f"mkt_{nm}_{label}"] = np.where(n > 0, (cs[c][r] - cs[c][l]) / np.maximum(n, 1), np.nan).astype(np.float32)
    return out
 
 
def add_cross_features(x):
    """Ratios between curve, pool and launch quantities."""
    def has(*cols):
        return all(c in x.columns for c in cols)
    if has("cf_n", "c_n"):
        x["raw_fail_share"] = safe_div(x["cf_n"].fillna(0), x["cf_n"].fillna(0) + x["c_n"].fillna(0))
    if has("a_n", "c_n"):
        x["amm_curve_trade_ratio"] = safe_div(x["a_n"], x["c_n"])
    if has("a_wallets", "c_wallets"):
        x["amm_curve_wallet_ratio"] = safe_div(x["a_wallets"], x["c_wallets"])
    if has("a_sol", "c_sol"):
        x["amm_curve_sol_ratio"] = safe_div(x["a_sol"], x["c_sol"])
    if has("a_sol", "a_depth_first"):
        x["amm_turnover_depth"] = safe_div(x["a_sol"], x["a_depth_first"])
    if has("a_buy_sol_max", "a_depth_first"):
        x["amm_max_buy_depth"] = safe_div(x["a_buy_sol_max"], x["a_depth_first"])
    if has("a_w2_sol", "a_depth_last"):
        x["amm_late_depth"] = safe_div(x["a_w2_sol"], x["a_depth_last"])
    if has("a_creator_sell_sol", "a_depth_last"):
        x["creator_sell_depth"] = safe_div(x["a_creator_sell_sol"], x["a_depth_last"])
    if has("a_bp_30_60", "a_top1_share", "a_w2_sol"):
        x["organic_late_flow"] = x["a_bp_30_60"].fillna(0) * (1 - x["a_top1_share"].fillna(1).clip(0, 1)) * np.log1p(x["a_w2_sol"].fillna(0).clip(lower=0))
    if has("a_depth_last", "migration_sol"):
        x["depth_vs_migration"] = safe_div(x["a_depth_last"], x["migration_sol"])
    # Log versions of heavy-tailed non-negative counts and volumes
    keys = ("_n", "wallets", "_sol", "depth", "gas", "fee", "duration", "activity", "pre_total", "pre_failed", "age_sec")
    skip = {"mt", "max_x", "finalx", "is_train"}
    for c in list(x.columns):
        if c.startswith("lg_") or c in skip or not pd.api.types.is_numeric_dtype(x[c]):
            continue
        if any(k in c for k in keys):
            v = x[c]
            if v.notna().any() and (v.dropna() >= 0).all() and v.dropna().max() > 50:
                x[f"lg_{c}"] = np.log1p(v)
    return x
 
 
def build_feature_frame(root, train, test, creation, migrations):
    """Assemble all features for train and test tokens in one frame (row order = train then test)."""
    base = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True, sort=False)
    for c in ("max_x", "finalx"):
        if c not in base.columns:
            base[c] = np.nan
    x = launch_features(base, creation, migrations)
    x["is_train"] = base["is_train"].values
    x["max_x"] = base["max_x"].values
    x["finalx"] = base["finalx"].values
    stage(f"launch features: {x.shape[1]} columns")
 
    tape, buyers = extract_tape_features(root, base[["mint", "day"]])
    x = x.merge(tape, on="mint", how="left")
    # train.csv / test.csv may not carry these columns; rebuild them from the tapes (same definitions)
    if "c_n" in x.columns:
        x["pre_total"] = x["pre_total"].fillna(x["c_n"])
    if "cf_n" in x.columns:
        x["pre_failed"] = x["pre_failed"].fillna(x["cf_n"].fillna(0)) if "c_n" in x.columns else x["pre_failed"]
    if "a_price_last" in x.columns:
        x["entry"] = x["entry"].fillna(x["a_price_last"])
    x["fail_ratio"] = safe_div(x["pre_failed"], x["pre_total"] + x["pre_failed"])
    x["log_entry"] = np.log(np.clip(x["entry"].astype("float64"), 1e-18, None))
    x["log_pre_total"] = np.log1p(x["pre_total"].clip(lower=0))
    x["log_pre_failed"] = np.log1p(x["pre_failed"].clip(lower=0))
    stage(f"tape features merged: {x.shape[1]} columns")
 
    lab = base.loc[base["is_train"] == 1, ["mint", "mt", "max_x", "finalx"]]
    for name, fn in (
        ("market regime", lambda: add_market_regime(x, lab)),
        ("creator history", lambda: add_creator_history(x, lab)),
        ("wallet reputation", (lambda: add_wallet_reputation(x, lab, buyers)) if CFG.USE_WALLET_REPUTATION else None),
    ):
        if fn is None:
            continue
        try:
            f = fn()
            if f is not None and f.shape[1] > 1:
                x = x.merge(f, on="mint", how="left")
        except Exception as exc:
            LOG.warning("%s skipped: %s", name, exc)
    x = add_cross_features(x)
    x = x.replace([np.inf, -np.inf], np.nan)
    num_cols = [c for c in x.columns if c != "mt" and pd.api.types.is_numeric_dtype(x[c])]
    x[num_cols] = x[num_cols].astype(np.float32)   # memory: float32 everywhere except the timestamp
    x["mt"] = base["mt"].values.astype(np.float64)
    del tape, buyers
    gc.collect()
    return x
 
 
# %% Feature selection
def candidate_columns(x):
    banned = {"mint", "mt", "day", "is_train", "max_x", "finalx", "creator"}
    tr = x[x["is_train"] == 1]
    cols = []
    for c in x.columns:
        if c in banned or not pd.api.types.is_numeric_dtype(x[c]):
            continue
        v = tr[c]
        if v.notna().mean() < 0.02 or v.nunique(dropna=True) <= 1:  # nearly empty or constant
            continue
        cols.append(c)
    return cols
 
 
def drop_correlated(x, cols, threshold, sample=30000):
    """Remove one feature of every near-duplicate pair using a training subsample."""
    tr = x[x["is_train"] == 1]
    sub = tr[cols].sample(min(sample, len(tr)), random_state=CFG.SEED)
    corr = sub.rank(pct=True).corr().abs().values  # Spearman via ranks
    keep, dropped = [], set()
    miss = sub.isna().mean().values
    order = np.argsort(miss)  # prefer features with fewer missing values
    for i in order:
        if i in dropped:
            continue
        keep.append(i)
        dups = np.where(corr[i] > threshold)[0]
        dropped.update(int(j) for j in dups if j != i)
    return [cols[i] for i in sorted(keep)]
 
 
def make_classifier(seed, level):
    """Gradient-boosted classifier. Higher levels have fewer positives -> simpler trees."""
    high = level >= 10
    if HAS_LGB:
        return lgb.LGBMClassifier(
            objective="binary", n_estimators=CFG.N_ESTIMATORS, learning_rate=0.04,
            num_leaves=7 if high else 15, min_child_samples=40 if high else 60, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=6.0, max_bin=127, n_jobs=CFG.N_JOBS,
            random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True,
        )
    return HistGradientBoostingClassifier(
        max_iter=min(CFG.N_ESTIMATORS, 160), learning_rate=0.06, max_leaf_nodes=7 if high else 15,
        min_samples_leaf=40 if high else 60, l2_regularization=6.0, max_bins=127, random_state=seed,
    )
 
 
def select_features(x, cols, first_val_start):
    """Importance-based pruning using only rows labelled before the first validation day."""
    cols = drop_correlated(x, cols, CFG.CORR_DROP_THRESHOLD)
    if len(cols) <= CFG.MAX_FEATURES:
        return cols
    tr = x[(x["is_train"] == 1) & (x["mt"] + CFG.LABEL_WINDOW + CFG.HISTORY_LAG <= first_val_start)]
    if len(tr) < CFG.MIN_TRAIN_ROWS:
        tr = x[x["is_train"] == 1]
    X = tr[cols].values.astype(np.float32)
    imp = np.zeros(len(cols))
    for level in (3.0, 5.0):
        y = (tr["max_x"].values >= level).astype(np.uint8)
        if y.sum() < 20:
            continue
        model = make_classifier(CFG.SEED, level)
        model.fit(X, y)
        if HAS_LGB:
            gain = model.booster_.feature_importance(importance_type="gain")
        else:  # permutation-free proxy for the scikit-learn fallback: univariate rank AUC
            gain = np.array([abs(_rank_auc(X[:, j], y) - 0.5) for j in range(X.shape[1])])
        imp += gain / max(gain.sum(), 1e-12)
    top = np.argsort(-imp)[: CFG.MAX_FEATURES]
    return [cols[i] for i in sorted(top)]
 
 
def _rank_auc(v, y):
    """Rank-based AUC of one feature against a binary target (NaN-safe)."""
    from scipy.stats import rankdata
 
    ok = ~np.isnan(v)
    if ok.sum() < 20 or y[ok].sum() == 0 or y[ok].sum() == ok.sum():
        return 0.5
    r = rankdata(v[ok])
    n1 = y[ok].sum()
    n0 = ok.sum() - n1
    return float((r[y[ok] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
 
 
# %% Exploratory data analysis
def run_eda(x, cols):
    """Save diagnostic plots to <output>/eda and log compact statistical findings."""
    if not HAS_MPL:
        LOG.warning("matplotlib unavailable; skipping EDA plots")
        return
    from scipy.stats import rankdata
 
    out = output_dir() / CFG.EDA_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    tr = x[x["is_train"] == 1].copy()
    tr["day"] = tr["day"].astype(str)
    mx, fx = tr["max_x"].values, tr["finalx"].values
 
    # 1. Dataset summary and reach rates
    levels = (2, 3, 5, 10, 20, 50)
    rates = {l: float((mx >= l).mean()) for l in levels}
    LOG.info("EDA | train=%d test=%d days=%d | median final x=%.3f | median max x=%.2f",
             len(tr), int((x["is_train"] == 0).sum()), tr["day"].nunique(), np.median(fx), np.median(mx))
    LOG.info("EDA | share reaching level: %s", ", ".join(f"{l}x={r:.3%}" for l, r in rates.items()))
 
    # 2. Buy-everything PnL by take-profit level (why selection is mandatory)
    grid = np.array([3, 4, 5, 7, 10, 15, 20, 30, 50], dtype=float)
    buy_all = [float(np.where(mx >= t, t - 1 - CFG.COST, np.maximum(fx - 1 - CFG.COST, -1)).sum()) for t in grid]
    LOG.info("EDA | buy-everything total PnL by tp: %s", ", ".join(f"{int(t)}:{v:,.0f}" for t, v in zip(grid, buy_all)))
 
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    ax[0, 0].hist(np.log10(np.clip(mx, 1e-3, None)), bins=70, color="#4c72b0")
    ax[0, 0].set(title="Sustained max multiple (log10)", xlabel="log10(max_x)", ylabel="tokens")
    ax[0, 1].hist(np.log10(np.clip(fx, 1e-3, None)), bins=70, color="#55a868")
    ax[0, 1].set(title="Final multiple (log10)", xlabel="log10(finalx)")
    xs = np.logspace(0, 2, 60)
    ax[0, 2].loglog(xs, [(mx >= v).mean() + 1e-9 for v in xs], color="#c44e52")
    ax[0, 2].set(title="Share of tokens reaching a level", xlabel="level (x)", ylabel="share")
    ax[1, 0].bar([str(int(t)) for t in grid], buy_all, color=["#c44e52" if v < 0 else "#55a868" for v in buy_all])
    ax[1, 0].set(title="Buy-everything PnL by take-profit", xlabel="tp", ylabel="PnL")
    daily = tr.groupby("day").agg(n=("mint", "size"), r3=("max_x", lambda s: (s >= 3).mean()), r5=("max_x", lambda s: (s >= 5).mean()))
    ax[1, 1].plot(daily.index, daily["r3"], label="reach 3x")
    ax[1, 1].plot(daily.index, daily["r5"], label="reach 5x")
    ax[1, 1].set(title="Daily reach rate (regime drift)", ylabel="share")
    ax[1, 1].tick_params(axis="x", rotation=60, labelsize=6)
    ax[1, 1].legend()
    hour = pd.to_datetime(tr["mt"], unit="s", utc=True).dt.hour
    hr = tr.groupby(hour)["max_x"].agg(n="size", r5=lambda s: (s >= 5).mean())
    ax[1, 2].bar(hr.index, hr["n"], color="#8172b2", alpha=0.6)
    ax2 = ax[1, 2].twinx()
    ax2.plot(hr.index, hr["r5"], color="#c44e52")
    ax[1, 2].set(title="Tokens per UTC hour (bars) and 5x rate (line)", xlabel="hour")
    fig.tight_layout()
    fig.savefig(out / "01_target_overview.png", dpi=110)
    plt.close(fig)
 
    # 3. Feature signal: rank correlation and single-feature AUC against reaching 5x
    sub = tr.sample(min(CFG.EDA_SAMPLE, len(tr)), random_state=CFG.SEED)
    y5 = (sub["max_x"].values >= 5).astype(np.uint8)
    lmx = np.log1p(np.clip(sub["max_x"].values, 0, 100))
    rows = []
    for c in cols:
        v = sub[c].values.astype(np.float64)
        ok = ~np.isnan(v)
        if ok.sum() < 200 or np.nanstd(v) == 0:
            continue
        rho = np.corrcoef(rankdata(v[ok]), rankdata(lmx[ok]))[0, 1]
        rows.append((c, rho, _rank_auc(v, y5), 1 - ok.mean()))
    sig = pd.DataFrame(rows, columns=["feature", "spearman_logmax", "auc_5x", "missing"]).dropna()
    sig["abs_rho"] = sig["spearman_logmax"].abs()
    sig = sig.sort_values("abs_rho", ascending=False)
    LOG.info("EDA | strongest rank correlations with log(max_x):\n%s", sig.head(12)[["feature", "spearman_logmax", "auc_5x"]].round(3).to_string(index=False))
    sig.to_csv(out / "feature_signal.csv", index=False)
 
    top = sig.head(20)
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    ax[0].barh(top["feature"][::-1], top["spearman_logmax"][::-1], color=["#c44e52" if v < 0 else "#55a868" for v in top["spearman_logmax"][::-1]])
    ax[0].set(title="Top features: Spearman with log(max_x)")
    miss = sig.sort_values("missing", ascending=False).head(20)
    ax[1].barh(miss["feature"][::-1], miss["missing"][::-1], color="#8172b2")
    ax[1].set(title="Highest missing share", xlim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / "02_feature_signal.png", dpi=110)
    plt.close(fig)
 
    # 4. Class-conditional distributions of the six strongest features
    best = list(sig.head(6)["feature"])
    if best:
        fig, ax = plt.subplots(2, 3, figsize=(16, 8))
        for a, c in zip(ax.ravel(), best):
            v = sub[c].astype(float)
            lo, hi = np.nanpercentile(v, [1, 99])
            for lab, color in ((0, "#4c72b0"), (1, "#c44e52")):
                vv = v[y5 == lab].clip(lo, hi).dropna()
                if len(vv):
                    a.hist(vv, bins=40, alpha=0.55, density=True, color=color, label="reach 5x" if lab else "no")
            a.set_title(c, fontsize=9)
        ax[0, 0].legend()
        fig.tight_layout()
        fig.savefig(out / "03_class_distributions.png", dpi=110)
        plt.close(fig)
 
    # 5. Redundancy between the strongest features
    top_c = list(sig.head(20)["feature"])
    if len(top_c) > 3:
        cm = sub[top_c].rank(pct=True).corr().values
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(cm, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(top_c)), top_c, rotation=90, fontsize=6)
        ax.set_yticks(range(len(top_c)), top_c, fontsize=6)
        fig.colorbar(im)
        ax.set_title("Spearman correlation of strongest features")
        fig.tight_layout()
        fig.savefig(out / "04_feature_correlation.png", dpi=110)
        plt.close(fig)
    stage(f"EDA figures written to {out}")
 
 
# %% Modelling: 
def level_labels(max_x, levels=CFG.LEVELS):
    return {lv: (max_x >= lv).astype(np.uint8) for lv in levels}
 
 
def fit_level_models(X, max_x, seed):
    """One classifier per take-profit level. Returns {level: model or constant probability}."""
    models = {}
    labels = level_labels(max_x)
    for j, lv in enumerate(CFG.LEVELS):
        y = labels[lv]
        if y.sum() < 10 or y.sum() == len(y):
            models[lv] = float(y.mean())  # too few positives for a stable model
            continue
        m = make_classifier(seed + j, lv)
        m.fit(X, y)
        models[lv] = m
    return models
 
 
def predict_levels(models, X):
    """Raw probabilities of reaching each level, shape (n, n_levels), forced non-increasing."""
    p = np.zeros((len(X), len(CFG.LEVELS)), dtype=np.float64)
    for j, lv in enumerate(CFG.LEVELS):
        m = models[lv]
        p[:, j] = m if isinstance(m, float) else m.predict_proba(X)[:, 1]
    return np.minimum.accumulate(p, axis=1)
 
 
def fit_calibrators(p_oof, max_x_oof):
    """Platt scaling per level on pooled out-of-fold predictions."""
    cals = []
    for j, lv in enumerate(CFG.LEVELS):
        y = (max_x_oof >= lv).astype(np.uint8)
        if y.sum() < 25 or y.sum() == len(y):
            cals.append(None)
            continue
        z = np.log(np.clip(p_oof[:, j], 1e-5, 1 - 1e-5) / (1 - np.clip(p_oof[:, j], 1e-5, 1 - 1e-5)))[:, None]
        cals.append(LogisticRegression(C=1.0, max_iter=500).fit(z, y))
    return cals
 
 
def apply_calibrators(cals, p):
    out = p.copy()
    for j, cal in enumerate(cals):
        if cal is None:
            continue
        q = np.clip(p[:, j], 1e-5, 1 - 1e-5)
        out[:, j] = cal.predict_proba(np.log(q / (1 - q))[:, None])[:, 1]
    return np.minimum.accumulate(out, axis=1)
 
 
def held_payoff_by_level(max_x, final_x):
    """Average payoff when the take-profit does not trigger (position held to the end of the hour)."""
    held = np.maximum(final_x - 1 - CFG.COST, -1.0)
    res = []
    for lv in CFG.LEVELS:
        miss = max_x < lv
        res.append(float(held[miss].mean()) if miss.any() else -0.95)
    return np.array(res)
 
 
def expected_value(p, held_miss):
    levels = np.array(CFG.LEVELS)[None, :]
    return p * (levels - 1 - CFG.COST) + (1 - p) * held_miss[None, :]
 
 
def decide(ev, min_ev):
    """Best level per token; skip if its expected value is below the margin. Each token is decided alone."""
    best = np.argmax(ev, axis=1)
    best_ev = ev[np.arange(len(ev)), best]
    tp = np.where(best_ev >= min_ev, np.array(CFG.LEVELS)[best], 0.0)
    return tp
 
 
def realised_pnl(tp, max_x, final_x):
    hit = max_x >= tp
    pnl = np.where(hit, tp - 1 - CFG.COST, np.maximum(final_x - 1 - CFG.COST, -1.0))
    return np.where(tp > 0, pnl, 0.0)
 
 
def walk_forward(x, cols):
    """Embargoed walk-forward over the last OOF_DAYS training days. Returns OOF arrays."""
    tr = x[x["is_train"] == 1].reset_index(drop=True)
    X = tr[cols].values.astype(np.float32)
    mt = tr["mt"].values
    days = tr["day"].astype(str).values
    udays = sorted(set(days))
    n_val = int(min(CFG.OOF_DAYS, max(2, len(udays) // 4)))
    val_days = udays[-n_val:]
    parts = []
    for k, vd in enumerate(val_days):
        if elapsed() > CFG.SKIP_CV_AFTER_SEC:
            LOG.warning("time guard: stopping validation after %d folds", k)
            break
        vi = np.where(days == vd)[0]
        v_start = int(pd.Timestamp(vd, tz="UTC").timestamp())
        ti = np.where(mt + CFG.LABEL_WINDOW + CFG.HISTORY_LAG <= v_start)[0]  # embargo: labels must be resolved
        if len(ti) < CFG.MIN_TRAIN_ROWS or len(vi) == 0:
            continue
        models = fit_level_models(X[ti], tr["max_x"].values[ti], CFG.SEED + k)
        p = predict_levels(models, X[vi])
        held = held_payoff_by_level(tr["max_x"].values[ti], tr["finalx"].values[ti])
        parts.append((vi, p, np.tile(held, (len(vi), 1))))
        stage(f"fold {vd}: train={len(ti)} valid={len(vi)}")
        del models
        gc.collect()
    if not parts:
        return None
    idx = np.concatenate([a for a, _, _ in parts])
    return {
        "p": np.vstack([b for _, b, _ in parts]),
        "held": np.vstack([c for _, _, c in parts]),
        "max_x": tr["max_x"].values[idx],
        "finalx": tr["finalx"].values[idx],
        "day": days[idx],
    }
 
 
def tune_policy(oof, cals):
    """Pick the EV margin that maximises a risk-adjusted daily PnL on out-of-fold data."""
    p = apply_calibrators(cals, oof["p"])
    ev = expected_value(p, oof["held"][0])
    rows = []
    days = np.array(sorted(set(oof["day"])))
    for margin in CFG.MIN_EV_GRID:
        tp = decide(ev, margin)
        pnl = realised_pnl(tp, oof["max_x"], oof["finalx"])
        daily = pd.Series(pnl).groupby(oof["day"]).sum().reindex(days, fill_value=0.0)
        n_tr = int((tp > 0).sum())
        rows.append((margin, float(pnl.sum()), float(daily.mean()), float(daily.std(ddof=0)), n_tr,
                     float(daily.mean() - CFG.RISK_AVERSION * daily.std(ddof=0))))
    tab = pd.DataFrame(rows, columns=["min_ev", "pnl", "daily_mean", "daily_std", "trades", "robust"])
    LOG.info("Policy search (out-of-fold)\n%s", tab.round(3).to_string(index=False))
    ok = tab[tab["trades"] >= CFG.MIN_OOF_TRADES]
    if ok.empty:
        return CFG.DEFAULT_MIN_EV, tab, False
    best = ok.sort_values(["robust", "pnl"], ascending=False).iloc[0]
    positive = bool(best["pnl"] > 0)
    return float(best["min_ev"]), tab, positive
 
 
# %% Final fit and prediction
def final_predict(x, cols, cals, min_ev):
    tr = x[x["is_train"] == 1]
    te = x[x["is_train"] == 0]
    Xtr = tr[cols].values.astype(np.float32)
    Xte = te[cols].values.astype(np.float32)
    held = held_payoff_by_level(tr["max_x"].values, tr["finalx"].values)
    ps = []
    for s in CFG.FINAL_SEEDS:
        models = fit_level_models(Xtr, tr["max_x"].values, CFG.SEED + 1000 + s)
        ps.append(predict_levels(models, Xte))
        del models
        gc.collect()
    p = apply_calibrators(cals, np.mean(ps, axis=0))
    ev = expected_value(p, held)
    tp = decide(ev, min_ev)
    return pd.Series(tp, index=te["mint"].values), ev
 
 
# %% Pipeline
def run_pipeline():
    stage(f"start | lightgbm={HAS_LGB} | cpu_jobs={CFG.N_JOBS}")
    root = find_data_dir()
    stage(f"data directory: {root}")
    train, test, sample = load_core_tables(root)
    stage(f"train={train.shape} test={test.shape} sample={sample.shape}")
 
    out_path = output_dir() / "submission.csv"
    write_submission(sample, None, out_path)  # safety net: valid all-skip file
    stage(f"safety submission written: {out_path}")
 
    mints = set(train["mint"]) | set(test["mint"])
    creation = migrations = None
    try:
        creation = read_csv_safe(root / "pumpfun_token_creation.csv", CREATION_COLS, mints)
    except Exception as exc:
        LOG.warning("token creation table unavailable: %s", exc)
    try:
        migrations = read_csv_safe(root / "pfamm_migrations.csv", MIGRATION_COLS, mints)
    except Exception as exc:
        LOG.warning("migrations table unavailable: %s", exc)
 
    x = build_feature_frame(root, train, test, creation, migrations)
    del creation, migrations
    gc.collect()
    cols = candidate_columns(x)
    stage(f"feature frame {x.shape}, candidate features {len(cols)}")
 
    if CFG.RUN_EDA and elapsed() < CFG.SKIP_EDA_AFTER_SEC:
        try:
            run_eda(x, cols)
        except Exception as exc:
            LOG.warning("EDA skipped: %s", exc)
 
    udays = sorted(x.loc[x["is_train"] == 1, "day"].astype(str).unique())
    n_val = int(min(CFG.OOF_DAYS, max(2, len(udays) // 4)))
    first_val_start = int(pd.Timestamp(udays[-n_val], tz="UTC").timestamp())
    cols = select_features(x, cols, first_val_start)
    stage(f"selected features: {len(cols)}")
 
    cals = [None] * len(CFG.LEVELS)
    min_ev, positive = CFG.DEFAULT_MIN_EV, True
    if elapsed() < CFG.SKIP_CV_AFTER_SEC:
        try:
            oof = walk_forward(x, cols)
            if oof is not None:
                cals = fit_calibrators(oof["p"], oof["max_x"])
                min_ev, tab, positive = tune_policy(oof, cals)
                stage(f"chosen min_ev={min_ev} | positive out-of-fold PnL={positive}")
        except Exception as exc:
            LOG.warning("validation failed, using default policy: %s\n%s", exc, traceback.format_exc())
    else:
        LOG.warning("time guard: validation skipped, using default policy")
 
    if not positive and not CFG.ALLOW_NEGATIVE_OOF_POLICY:
        LOG.warning("no out-of-fold edge found; submitting skip-all (zero PnL by definition)")
        return sample, pd.Series(dtype=float)
 
    tp, _ = final_predict(x, cols, cals, min_ev)
    stage(f"trades on test: {(tp > 0).sum()} of {len(tp)} | level counts: {tp[tp > 0].value_counts().sort_index().to_dict()}")
    return sample, tp
 
 
def main():
    out_path = output_dir() / "submission.csv"
    sample = None
    try:
        sample, tp = run_pipeline()
        write_submission(sample, tp.to_dict() if len(tp) else None, out_path)
        stage(f"final submission written and validated: {out_path}")
    except Exception as exc:
        LOG.error("pipeline failed: %s\n%s", exc, traceback.format_exc())
        # Keep the safety submission if it already exists; otherwise build one from test/sample.
        if not out_path.exists():
            try:
                root = find_data_dir()
                _, test, sample = load_core_tables(root)
                write_submission(sample, None, out_path)
            except Exception as exc2:
                LOG.error("could not write fallback submission: %s", exc2)
                raise
    return 0
 
 
if __name__ == "__main__":
    main()
 
```


# kozykappa_lb6.67

## markdown
# Pump.fun: probability and conditional recovery rebuild

This revision combines the **independent reach classifiers** from the supplied
7.9-LB example with the **conditional missed-target recovery** idea from the
6.67892-LB example. Those scores belong to September runs, not this notebook.
Every estimator is fitted inside the run; no test outcomes are loaded.

**Kaggle settings:** CPU, Internet off, competition dataset attached. Attach the
existing `token_features.parquet` to avoid rebuilding features on its matching
daily universe. `MODE='auto'` checks its full token list and current label-derived
histories; a stale cache triggers a raw-tape rebuild. Cached modeling takes a few
minutes locally. The raw extraction previously took 37–50 minutes on Kaggle.
Use `MODE='cached'` if you prefer to stop early when the cache is stale.
Use `MODE='raw'` for the daily league bot, which does not mount your private cache.
## Snapshot features and available history

Executed curve trades supply volumes and prices. Failed curve attempts are
separate demand features. AMM B/S is already relative to the token and is never
flipped by pair orientation. Price uses effective reserves including virtual
quote reserves. Stable `(slot, tx_idx, file order)` preserves multiple real swaps
in one transaction. Both tapes are cut again at migration +60 seconds.

Creator and wallet histories use only earlier labels available outside the
current UTC day's two-hour training gap. Labels resolve at migration +60s +1h.
Observed inventory measures trade flows; external transfers are unavailable.
Addresses are lookup keys, never estimator inputs. Raw extraction is included
so new daily inputs do not depend on a manually supplied feature cache.

## Models and decisions

One classifier per TP predicts the chance of reaching `[3,4,5,7,10,15]`.
A shared shallow regression model estimates the terminal payoff **conditional
on missing that TP**. This replaces a market-wide recovery average with a
token-specific estimate. Squared loss estimates a conditional mean, which is
the quantity required for expected profit. Only regression training targets
are conservatively capped at the TP payoff; scoring uses unchanged labels.
Both model components use the same two seeds in validation and final fitting.

Training rows before the first OOF day select 90 features. Fourteen daily folds
each fit on the preceding 30 days with a two-hour gap. The first seven days fit
probability calibration. The following seven evaluate it. The fixed **0.1 EV
margin** comes from the supplied example and is not tuned on these later days.
There is no test-day top-K selection or minimum purchase count.

For each token choose the TP with greatest
`p(hit)*(TP-1.3) + (1-p(hit))*predicted_missed_target_payoff`;
buy only if it clears the margin. The small historical evaluation never globally
overrides fitted decisions with `skip_all`. Negative evaluation is printed.
A failed run or zero selected test trades stops without exporting a new all-zero
`submission.csv`. Predictions and reasons are saved for diagnosis.

October dates have been reused in earlier development. These are exploratory
temporal results, not an independent holdout. A nonzero CSV does not establish
a positive leaderboard score. The historical September scores cannot transfer
to a different test day.


## code (trimmed)
```
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='4'
from pathlib import Path
import time,json,gc,warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
CFG={
    'DATA':None,'OUT':None,'MODE':'auto','FEATURE_CACHE':None,
    'seed':20261002,'threads':4,'trees':220,'max_features':90,
    'ensemble_seeds':[0,17],'tp_grid':[3.,4.,5.,7.,10.,15.],
    'min_ev':.1,'min_train':1500,'model_lookback_days':30,
    'tuning_days':7,'audit_days':7,
    'history_resolution_seconds':3660,'history_entity_prior':12.,
}
OUT=Path(CFG['OUT'] or ('/kaggle/working' if Path('/kaggle/working').exists() else 'outputs'))
OUT.mkdir(parents=True,exist_ok=True)
STARTED=time.monotonic()
warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning)
print({'lightgbm':lgb.__version__,'numpy':np.__version__,'pandas':pd.__version__})

"""Snapshot-safe microstructure features; no labels or cross-token aggregates here."""
import re
from collections import defaultdict
import numpy as np
import pandas as pd

SOL_ADDRESS = 'So11111111111111111111111111111111111111112'
CURVE_COLUMNS = ['mint','wallet','signing_wallet','fee_payer','ts','ts_rel','direction','sol','tok',
    'new_price','failed','slot','tx_idx','ix_idx','signature','virtual_sol_balance_after',
    'virtual_token_balance_after','provided_gas_fee','provided_gas_limit','fee','consumed_gas',
    'tip_index','min_amount_out','max_amount_in','holder_rewards','holder_rewards_bps',
    'instruction_type','parent_program','num_signatures']
AMM_COLUMNS = ['mint','signing_wallet','fee_payer','ts','ts_rel','direction','sol','tok','new_price',
    'slot','tx_idx','signature','base_token','quote_token','pool',
    'pool_base_token_reserves_before','pool_quote_token_reserves_before',
    'pool_base_token_reserves_after','pool_quote_token_reserves_after','virtual_quote_reserves',
    'lp_fee','protocol_fee','coin_creator_fees','lp_fee_basis_points','protocol_fee_basis_points',
    'coin_creator_fees_basis_points','provided_gas_fee','provided_gas_limit','fee','consumed_gas',
    'can_boost','base_supply','is_exact_quote','parent_program']


def _num(frame, name, default=0.):
    if name not in frame:
        return np.full(len(frame), default, dtype=np.float64)
    return pd.to_numeric(frame[name], errors='coerce').fillna(default).to_numpy(dtype=np.float64)


def _div(a, b, default=0.):
    return float(a / b) if np.isfinite(b) and abs(b) > 1e-12 else float(default)


def _clean_address(s):
    return s.fillna('').astype(str).str.replace('\x00','',regex=False).str.replace(r'\\0','',regex=False)


def _prepare_tape(frame, tokens, is_curve, keep_order=True, include_price=True):
    if frame is None or len(frame) == 0:
        return pd.DataFrame(columns=['mint','wallet','_ts','_rel','_buy','_sol','_tok','_price','_failed'])
    d = frame.copy()
    if 'mint' not in d:
        if is_curve and 'base_coin' in d:
            d['mint'] = d['base_coin']
        elif not is_curve and {'base_token','quote_token'}.issubset(d.columns):
            d['mint'] = np.where(d['base_token'].eq(SOL_ADDRESS), d['quote_token'], d['base_token'])
        else:
            raise ValueError('Tape must contain mint or raw pair sides')
    d['mint'] = _clean_address(d['mint'])
    mt_map = tokens.set_index('mint')['mt']
    d['_mt'] = d['mint'].map(mt_map)
    d = d.loc[d['_mt'].notna()].copy()
    if not len(d):
        return _prepare_tape(None, tokens, is_curve)
    if 'ts' in d:
        d['_ts'] = _num(d, 'ts', np.nan)
    elif 'ts_rel' in d:
        d['_ts'] = d['_mt'].to_numpy() + _num(d, 'ts_rel')
    elif 'block_time' in d:
        d['_ts'] = pd.to_datetime(d['block_time'], utc=True).astype('int64') / 1e9
    else:
        raise ValueError('Tape must contain ts, ts_rel, or block_time')
    d['_rel'] = d['_ts'] - d['_mt']
    # Check absolute event time instead of trusting a stale ts_rel column.
    valid = np.isfinite(d['_ts']) & d['_rel'].le(60) & d['_rel'].ge(-30*86400)
    if not is_curve:
        valid &= d['_rel'].ge(0)
    d = d.loc[valid].copy()
    wallet_col = 'wallet' if 'wallet' in d else 'signing_wallet'
    d['wallet'] = _clean_address(d[wallet_col]) if wallet_col in d else ''
    direction = d['direction'].astype(str).str.lower() if 'direction' in d else pd.Series('',index=d.index)
    # Both supplied directions are token-normalized. Pair orientation never flips this flag.
    d['_buy'] = direction.isin(['buy','b','buy_v2','buy_exact_quote_in_v2','buy_exact_sol_in'])
    d['_sol'] = _num(d, 'sol') if 'sol' in d else _num(d,'quote_coin_amount')/1e9
    d['_tok'] = _num(d, 'tok') if 'tok' in d else _num(d,'base_coin_amount')/1e6
    d['_failed'] = _num(d,'failed') != 0 if is_curve else False
    d['_price'] = _num(d,'new_price')
    # Recompute from the effective reserves, also repairing old preview CSV prices.
    if include_price and is_curve and {'virtual_sol_balance_after','virtual_token_balance_after'}.issubset(d.columns):
        qs, bs = _num(d,'virtual_sol_balance_after'), _num(d,'virtual_token_balance_after')
        d['_price'] = np.divide(qs,bs,out=np.zeros(len(d)),where=bs>0)
    elif include_price and not is_curve and {'base_token','pool_base_token_reserves_after','pool_quote_token_reserves_after'}.issubset(d.columns):
        base_sol = d['base_token'].eq(SOL_ADDRESS).to_numpy()
        base = _num(d,'pool_base_token_reserves_after')
        quote = _num(d,'pool_quote_token_reserves_after') + _num(d,'virtual_quote_reserves')
        p = np.divide(quote,base,out=np.zeros(len(d)),where=base>0)
        inverted = np.divide(base,quote,out=np.zeros(len(d)),where=quote>0)
        d['_price'] = np.where(base_sol,inverted,p)
    d.loc[d['_failed'],'_price'] = 0.
    d['_order'] = np.arange(len(d),dtype=np.int64)
    # Stable chain order; file order is authoritative for multiple swaps in a transaction.
    if keep_order and {'slot','tx_idx'}.issubset(d.columns):
        d = d.sort_values(['slot','tx_idx','_order'],kind='stable')
    return d

def _trade_stats(out, prefix, g):
    """All features use executed rows; caller handles reverted attempts separately."""
    n = len(g)
    out[prefix+'n'] = n
    if not n:
        return
    b = g['_buy'].to_numpy(bool)
    s = g['_sol'].to_numpy(float)
    tok = g['_tok'].to_numpy(float)
    rel = g['_rel'].to_numpy(float)
    p = g['_price'].to_numpy(float)
    w = g['wallet'].to_numpy(str)
    buy_sol,sell_sol = s[b].sum(),s[~b].sum()
    out.update({prefix+'buy_n':int(b.sum()),prefix+'sell_n':int((~b).sum()),
        prefix+'sol':s.sum(),prefix+'tok':tok.sum(),prefix+'buy_sol':buy_sol,prefix+'sell_sol':sell_sol,
        prefix+'net_sol':buy_sol-sell_sol,prefix+'buy_sol_share':_div(buy_sol,s.sum()),
        prefix+'buy_count_share':b.mean(),prefix+'sol_mean':s.mean(),prefix+'sol_median':np.median(s),
        prefix+'sol_q90':np.quantile(s,.9),prefix+'sol_max':s.max(),
        prefix+'whale3_sol_share':_div(s[s>=3].sum(),s.sum()),
        prefix+'dust_share':np.mean(s<.01),prefix+'sol_cv':_div(s.std(),s.mean()),
        prefix+'wallets':len(np.unique(w[w!=''])),
        prefix+'buy_wallets':len(np.unique(w[b & (w!='')])),
        prefix+'sell_wallets':len(np.unique(w[(~b) & (w!='')])),
        prefix+'duration':max(0.,rel[-1]-rel[0]),prefix+'last_rel':rel[-1],
        prefix+'first_rel':rel[0],prefix+'sol_per_trade':_div(s.sum(),n),
        prefix+'amount_unique_share':_div(len(np.unique(np.round(s,5))),n)})
    if np.any(b):
        out[prefix+'buy_size_mean'] = s[b].mean()
    if np.any(~b):
        out[prefix+'sell_size_mean'] = s[~b].mean()
    out[prefix+'buy_sell_size_ratio'] = _div(s[b].mean() if b.any() else 0.,s[~b].mean() if (~b).any() else 0.)
    counts = np.unique(np.floor(rel),return_counts=True)[1]
    out[prefix+'max_trades_second'] = counts.max()
    out[prefix+'active_seconds'] = len(counts)
    out[prefix+'second_concentration'] = _div(np.square(counts).sum(),n*n)
    out[prefix+'rate'] = _div(n,max(1,rel.max()-rel.min()))
    gaps = np.diff(rel)
    if len(gaps):
        gaps = np.maximum(gaps,0)
        out[prefix+'gap_mean'] = gaps.mean()
        out[prefix+'gap_cv'] = _div(gaps.std(),gaps.mean())
        out[prefix+'max_gap'] = gaps.max()
        out[prefix+'zero_gap_share'] = np.mean(gaps==0)
    vp = p[p>0]
    if len(vp):
        lp = np.log(vp)
        lr = np.diff(lp)
        out.update({prefix+'price_first':vp[0],prefix+'price_last':vp[-1],
            prefix+'price_return':_div(vp[-1],vp[0])-1.,
            prefix+'price_high_to_last':_div(vp.max(),vp[-1]),
            prefix+'price_last_to_low':_div(vp[-1],vp.min()),
            prefix+'price_range_log':lp.max()-lp.min(),prefix+'price_log_std':lp.std(),
            prefix+'max_drawdown':np.min(vp/np.maximum.accumulate(vp))-1.,
            prefix+'last_vs_mean':_div(vp[-1],vp.mean()),
            prefix+'last_vs_median':_div(vp[-1],np.median(vp)),
            prefix+'time_high_frac':_div(np.argmax(vp),max(1,len(vp)-1))})
        if len(lr):
            out[prefix+'logret_std'] = lr.std()
            out[prefix+'logret_up_share'] = np.mean(lr>0)
            out[prefix+'realized_variation'] = np.square(lr).sum()
            out[prefix+'abs_logret_sum'] = np.abs(lr).sum()
            out[prefix+'trend_efficiency'] = _div(abs(lp[-1]-lp[0]),np.abs(lr).sum())
            out[prefix+'largest_jump'] = np.abs(lr).max()
            if len(lr)>2 and lr[:-1].std()>0 and lr[1:].std()>0:
                out[prefix+'return_autocorr'] = np.corrcoef(lr[:-1],lr[1:])[0,1]
        # A robust log-price slope in event time; timestamps remain in chain order.
        if len(vp)==n and rel.std()>0:
            out[prefix+'logprice_slope'] = np.cov(rel,lp,ddof=0)[0,1]/np.var(rel)
            out[prefix+'price_flow_alignment'] = _div(np.sum(np.diff(lp)*np.where(b[1:],1.,-1.)),np.abs(np.diff(lp)).sum())
    # Transaction multiplicity is a feature, never grounds for dropping real swaps.
    if 'signature' in g:
        sig_counts = g['signature'].value_counts().to_numpy()
        out[prefix+'transactions'] = len(sig_counts)
        out[prefix+'multi_swap_tx_share'] = _div(sig_counts[sig_counts>1].sum(),n)
    if 'slot' in g:
        slot_counts = g['slot'].value_counts().to_numpy()
        out[prefix+'slots'] = len(slot_counts)
        out[prefix+'max_slot_share'] = _div(slot_counts.max(),n)
    for col,scale in [('fee',1e9),('provided_gas_fee',1e9),('consumed_gas',1.),('holder_rewards',1e9)]:
        if col in g:
            x = _num(g,col)/scale
            out[prefix+col+'_mean'] = x.mean()
            out[prefix+col+'_q90'] = np.quantile(x,.9)
    if 'consumed_gas' in g and 'provided_gas_limit' in g:
        a,c = _num(g,'consumed_gas'),_num(g,'provided_gas_limit')
        ratio=np.divide(a,c,out=np.zeros(n),where=c>0)
        out[prefix+'gas_limit_utilization'] = ratio.mean()
    if 'tip_index' in g:
        out[prefix+'tip_share'] = np.mean(_num(g,'tip_index',-1)>=0)
    if 'parent_program' in g:
        parent = g['parent_program'].fillna('').astype(str)
        out[prefix+'router_share'] = np.mean(parent.ne(''))
        out[prefix+'router_unique'] = parent[parent.ne('')].nunique()
    if 'fee_payer' in g:
        payer = _clean_address(g['fee_payer']).to_numpy(str)
        out[prefix+'sponsored_share'] = np.mean(payer!=w)
        out[prefix+'fee_payers'] = len(np.unique(payer[payer!='']))
        payer_counts=np.unique(payer,return_counts=True)[1]
        out[prefix+'payer_top_share']=_div(payer_counts.max(),n)


def _window_stats(out, prefix, g):
    """Compact window signals; expensive execution/router metadata uses full tapes only."""
    n=len(g)
    out[prefix+'n']=n
    if not n:
        return
    b=g['_buy'].to_numpy(bool)
    s=g['_sol'].to_numpy(float)
    rel=g['_rel'].to_numpy(float)
    w=g['wallet'].to_numpy(str)
    p=g['_price'].to_numpy(float)
    bs=s[b].sum(); ss=s[~b].sum(); vol=bs+ss
    out.update({prefix+'buy_n':b.sum(),prefix+'sell_n':(~b).sum(),
        prefix+'sol':vol,prefix+'buy_sol':bs,prefix+'sell_sol':ss,prefix+'net_sol':bs-ss,
        prefix+'buy_sol_share':_div(bs,vol),prefix+'buy_count_share':b.mean(),
        prefix+'sol_mean':s.mean(),prefix+'sol_max':s.max(),
        prefix+'whale3_sol_share':_div(s[s>=3].sum(),vol),
        prefix+'dust_share':np.mean(s<.01),prefix+'sol_cv':_div(s.std(),s.mean()),
        prefix+'wallets':len(np.unique(w[w!=''])),
        prefix+'buy_wallets':len(np.unique(w[b&(w!='')])),
        prefix+'sell_wallets':len(np.unique(w[(~b)&(w!='')])),
        prefix+'last_rel':rel[-1],prefix+'first_rel':rel[0],
        prefix+'duration':max(0.,rel[-1]-rel[0]),
        prefix+'rate':_div(n,max(1.,rel.max()-rel.min())),
        prefix+'volume_hhi':_div(np.square(s).sum(),vol*vol)})
    p=p[p>0]
    if len(p):
        lp=np.log(p); lr=np.diff(lp)
        out.update({prefix+'price_first':p[0],prefix+'price_last':p[-1],
            prefix+'price_return':_div(p[-1],p[0])-1.,
            prefix+'price_high_to_last':_div(p.max(),p[-1]),
            prefix+'price_last_to_low':_div(p[-1],p.min()),
            prefix+'price_range_log':lp.max()-lp.min(),
            prefix+'max_drawdown':np.min(p/np.maximum.accumulate(p))-1.})
        if len(lr):
            out[prefix+'logret_std']=lr.std()
            out[prefix+'realized_variation']=np.square(lr).sum()
            out[prefix+'logret_up_share']=np.mean(lr>0)
            out[prefix+'trend_efficiency']=_div(abs(lp[-1]-lp[0]),np.abs(lr).sum())


def _wallet_table(g):
    if not len(g):
        return pd.DataFrame(columns=['buy_sol','sell_sol','buy_tok','sell_tok','n','first_ts','last_ts'])
    w=g['wallet'].to_numpy(str)
    unique, inv = np.unique(w,return_inverse=True)
    b=g['_buy'].to_numpy(bool)
    sol=g['_sol'].to_numpy(float)
    tok=g['_tok'].to_numpy(float)
    ts=g['_ts'].to_numpy(float)
    first=np.full(len(unique),np.inf); last=np.full(len(unique),-np.inf)
    np.minimum.at(first,inv,ts); np.maximum.at(last,inv,ts)
    return pd.DataFrame({'buy_sol':np.bincount(inv,weights=sol*b),
        'sell_sol':np.bincount(inv,weights=sol*(~b)),
        'buy_tok':np.bincount(inv,weights=tok*b),'sell_tok':np.bincount(inv,weights=tok*(~b)),
        'n':np.bincount(inv),'first_ts':first,'last_ts':last},index=unique).drop(index='',errors='ignore')

def _concentration(out,prefix,table):
    if not len(table):
        out[prefix+'wallets']=0
        return
    gross=(table['buy_sol']+table['sell_sol']).to_numpy()
    buy=table['buy_sol'].to_numpy()
    tok=(table['buy_tok']-table['sell_tok']).to_numpy()
    positive=np.maximum(tok,0)
    out[prefix+'wallets']=len(table)
    out[prefix+'buy_only_share']=np.mean((buy>0)&(table['sell_sol'].to_numpy()==0))
    out[prefix+'roundtrip_wallet_share']=np.mean((buy>0)&(table['sell_sol'].to_numpy()>0))
    both=(buy>0)&(table['sell_sol'].to_numpy()>0)
    out[prefix+'roundtrip_volume_share']=_div(gross[both].sum(),gross.sum())
    out[prefix+'gross_hhi']=_div(np.square(gross).sum(),gross.sum()**2)
    out[prefix+'buy_hhi']=_div(np.square(buy).sum(),buy.sum()**2)
    out[prefix+'observed_holders']=np.sum(positive>0)
    out[prefix+'observed_net_tok']=tok.sum()
    out[prefix+'negative_inventory_wallet_share']=np.mean(tok<0)
    out[prefix+'inventory_retention']=_div(positive.sum(),table['buy_tok'].sum())
    for k in [1,3,5,10]:
        out[prefix+f'buy_top{k}_share']=_div(np.sort(buy)[-k:].sum(),buy.sum())
        out[prefix+f'holder_top{k}_share']=_div(np.sort(positive)[-k:].sum(),positive.sum())
        out[prefix+f'gross_top{k}_share']=_div(np.sort(gross)[-k:].sum(),gross.sum())
    if positive.sum()>0:
        x=np.sort(positive)
        out[prefix+'holder_gini']=_div(np.sum((2*np.arange(1,len(x)+1)-len(x)-1)*x),len(x)*x.sum())
    out[prefix+'repeat_wallet_share']=np.mean(table['n'].to_numpy()>1)
    out[prefix+'max_wallet_trades']=table['n'].max()


def _failure_features(out,f,c):
    out['fail_n']=len(f)
    out['fail_attempt_share']=_div(len(f),len(f)+len(c))
    if not len(f):
        return
    buy=f['_buy'].to_numpy(bool)
    out['fail_buy_share']=buy.mean()
    out['fail_wallets']=f['wallet'].nunique()
    fw=set(f['wallet'])-{''}; cw=set(c['wallet'])-{''}
    out['fail_wallet_execution_share']=_div(len(fw&cw),len(fw))
    vc=f['wallet'].value_counts().to_numpy()
    out['fail_top_wallet_share']=_div(vc.max(),len(f))
    out['fail_concentration']=_div(np.square(vc).sum(),len(f)**2)
    for sec in [10,60,300,3600]:
        r=f.loc[f['_rel'].ge(-sec)]
        out[f'fail_last{sec}_n']=len(r)
        out[f'fail_last{sec}_wallets']=r['wallet'].nunique()
    for col in ['min_amount_out','max_amount_in','provided_gas_fee','fee','consumed_gas']:
        if col in f:
            x=_num(f,col)
            out['fail_'+col+'_mean']=x.mean()
            out['fail_'+col+'_q90']=np.quantile(x,.9)
    if 'provided_gas_fee' in f and 'provided_gas_fee' in c:
        out['fail_vs_exec_gas']=_div(_num(f,'provided_gas_fee').mean(),_num(c,'provided_gas_fee').mean() if len(c) else 0.)
    if 'tip_index' in f:
        out['fail_tip_share']=np.mean(_num(f,'tip_index',-1)>=0)


def _reserve_features(out,a):
    needed={'base_token','pool_base_token_reserves_after','pool_quote_token_reserves_after'}
    if not len(a) or not needed.issubset(a.columns):
        return
    bs=a['base_token'].eq(SOL_ADDRESS).to_numpy()
    base,quote=_num(a,'pool_base_token_reserves_after'),_num(a,'pool_quote_token_reserves_after')
    virt=_num(a,'virtual_quote_reserves')
    sol=np.where(bs,base,quote)/1e9
    tok=np.where(bs,quote,base)/1e6
    effsol=np.where(bs,base,quote+virt)/1e9
    efftok=np.where(bs,quote+virt,base)/1e6
    out.update({'pool_sol_first':sol[0],'pool_sol_last':sol[-1],
        'pool_sol_min':sol.min(),'pool_sol_change':sol[-1]-sol[0],
        'pool_sol_ratio':_div(sol[-1],sol[0]),'pool_tok_last':tok[-1],
        'pool_tok_ratio':_div(tok[-1],tok[0]),'pool_effective_sol':effsol[-1],
        'pool_effective_tok':efftok[-1],
        'pool_virtual_quote_fraction':_div(virt[-1],quote[-1]+virt[-1]),
        'pool_virtual_quote_first_fraction':_div(virt[0],quote[0]+virt[0]),
        'amm_turnover_depth':_div(a['_sol'].sum(),sol[-1]),
        'amm_netflow_depth':_div(a.loc[a['_buy'],'_sol'].sum()-a.loc[~a['_buy'],'_sol'].sum(),effsol[-1]),
        'pool_price_liquidity_elasticity':_div(a['_price'].iloc[-1]/a['_price'].iloc[0]-1.,sol[-1]/sol[0]-1.) if sol[0]>0 and a['_price'].iloc[0]>0 else 0.})
    # Constant-product arithmetic: SOL needed to lift this exact pool absent competing flow.
    # This is a physical depth feature, not a claim about achievable future execution.
    for tp in [3,5,10]:
        out[f'pool_sol_needed_{tp}x']=effsol[-1]*(np.sqrt(tp)-1.)
    if {'pool_base_token_reserves_before','pool_quote_token_reserves_before'}.issubset(a.columns):
        bb,bq=_num(a,'pool_base_token_reserves_before'),_num(a,'pool_quote_token_reserves_before')
        if len(a)>1:
            if 'pool' in a:
                same=a['pool'].astype(str).to_numpy()[1:]==a['pool'].astype(str).to_numpy()[:-1]
            else:
                same=np.ones(len(a)-1,bool)
            diff=np.abs(base[:-1]-bb[1:])/np.maximum(np.abs(base[:-1]),1.)
            out['pool_chain_discontinuity_share']=np.mean(diff[same]>1e-7) if same.any() else 0.
        k_after=base*(quote+virt); k_before=bb*(bq+virt)
        logr=np.log(np.maximum(k_after,1.))-np.log(np.maximum(k_before,1.))
        out['pool_k_growth_sum']=logr.sum()
        out['pool_k_change_abs_max']=np.abs(logr).max()
        before=np.where(bs,np.divide(bb,bq+virt,out=np.zeros(len(a)),where=(bq+virt)>0),np.divide(bq+virt,bb,out=np.zeros(len(a)),where=bb>0))
        p=a['_price'].to_numpy()
        impact=np.abs(np.log(np.maximum(p,1e-30)/np.maximum(before,1e-30)))
        out['amm_price_impact_median']=np.median(impact)
        out['amm_price_impact_q90']=np.quantile(impact,.9)
    for col in ['lp_fee_basis_points','protocol_fee_basis_points','coin_creator_fees_basis_points','can_boost','is_exact_quote']:
        if col in a:
            x=_num(a,col); out['amm_'+col+'_mean']=x.mean(); out['amm_'+col+'_last']=x[-1]
    for col in ['lp_fee','protocol_fee','coin_creator_fees']:
        if col in a:
            out['amm_'+col+'_sol']=_num(a,col).sum()/1e9
    if 'base_supply' in a and not bs[-1]:
        out['pool_supply_share']=_div(base[-1],_num(a,'base_supply')[-1])
    out['amm_sol_to_effective_depth_max']=np.max(np.divide(a['_sol'].to_numpy(),effsol,out=np.zeros(len(a)),where=effsol>0))


def _launch_features(out, row, mt):
    if row is None:
        out['creation_missing']=1
        return
    out['creation_missing']=0
    for name in ['bundle_size','gas_used','amount_of_instructions','amount_of_lookup_reads',
        'amount_of_lookup_writes','bundled_buys_count','creation_ix_index','pf_program_index',
        'direct_pf_invocation','mayhem_mode','is_cashback_enabled']:
        value=pd.to_numeric(row.get(name,np.nan),errors='coerce')
        out['launch_'+name]=float(value) if pd.notna(value) else np.nan
    out['launch_bundled_tok']=float(pd.to_numeric(row.get('bundled_buys',0),errors='coerce') or 0.)/1e6
    out['launch_dev_balance_raw']=float(pd.to_numeric(row.get('dev_balance',0),errors='coerce') or 0.)
    created=pd.to_numeric(row.get('created_ts',np.nan),errors='coerce')
    out['launch_age_seconds']=mt-created if pd.notna(created) else np.nan
    out['launch_age_log1p']=np.log1p(max(0.,mt-created)) if pd.notna(created) else np.nan
    for name in ['name','symbol']:
        text=str(row.get(name,''))
        out['launch_'+name+'_length']=len(text)
        out['launch_'+name+'_digits']=_div(sum(c.isdigit() for c in text),len(text))
        out['launch_'+name+'_uppercase']=_div(sum(c.isupper() for c in text),len(text))
        out['launch_'+name+'_nonascii']=_div(sum(ord(c)>127 for c in text),len(text))
        out['launch_'+name+'_words']=len(text.split())
    structure=str(row.get('bundle_structure',''))
    # The bundle syntax explicitly marks token amount and SOL amount of launch buys.
    buys=re.findall(r'\d+B:(\d+):(\d+)',structure)
    sol=np.array([int(q)/1e9 for _,q in buys],dtype=float)
    tok=np.array([int(q)/1e6 for q,_ in buys],dtype=float)
    out['launch_bundle_quote_limit_sol']=sol.sum() if len(sol) else 0.
    out['launch_bundle_requested_tok']=tok.sum() if len(tok) else 0.
    out['launch_bundle_quote_limit_top_share']=_div(sol.max(),sol.sum()) if len(sol) else 0.
    out['launch_bundle_transfer_n']=len(re.findall(r'\d+T:',structure))
    transfers=re.findall(r'\d+T:[^\s:]+:(\d+)',structure)
    out['launch_bundle_transfer_sol']=sum(int(x) for x in transfers)/1e9
    gas_prices=re.findall(r'\d+GP:(\d+)',structure)
    out['launch_bundle_gas_price_max']=max([int(x) for x in gas_prices],default=0)
    gas_limits=re.findall(r'\d+GL:(\d+)',structure)
    out['launch_bundle_gas_limit_max']=max([int(x) for x in gas_limits],default=0)

def build_day_features(curve, amm, tokens, creation=None, migrations=None):
    """Return numeric per-mint features and bounded snapshot-safe wallet exposures.

    Trade history reconstructs *observable* inventory only: transfers and balances
    outside these venues are not observable and never presented as actual ownership.
    Reverted curve rows measure attempted demand, never trades/volume/price.
    """
    universe=tokens[['mint','mt']].copy()
    universe['mint']=_clean_address(universe['mint'])
    if universe['mint'].duplicated().any():
        raise ValueError('tokens must have one row per mint')
    universe['mt']=pd.to_numeric(universe['mt'],errors='raise')
    c_all=_prepare_tape(curve,universe,True)
    a_all=_prepare_tape(amm,universe,False)
    c_groups={m:g for m,g in c_all.groupby('mint',sort=False)}
    a_groups={m:g for m,g in a_all.groupby('mint',sort=False)}
    creation_map={}
    if creation is not None and len(creation) and 'mint' in creation:
        cc=creation.copy(); cc['mint']=_clean_address(cc['mint'])
        cc=cc.loc[cc['mint'].isin(universe['mint'])]
        creation_map=cc.drop_duplicates('mint',keep='first').set_index('mint').to_dict('index')
    migration_map={}
    if migrations is not None and len(migrations) and 'mint' in migrations:
        mm=migrations.copy(); mm['mint']=_clean_address(mm['mint'])
        mm=mm.loc[mm['mint'].isin(universe['mint'])]
        migration_map=mm.drop_duplicates('mint',keep='last').set_index('mint').to_dict('index')
    empty=c_all.iloc[:0]
    output=[]; records=[]
    for mint,mt in universe[['mint','mt']].itertuples(index=False,name=None):
        ca=c_groups.get(mint,empty)
        c=ca.loc[~ca['_failed'].astype(bool)]
        f=ca.loc[ca['_failed'].astype(bool)]
        a=a_groups.get(mint,a_all.iloc[:0])
        out={'mint':mint,'curve_missing':int(not len(c)),'amm_missing':int(not len(a))}
        _trade_stats(out,'c_',c)
        _trade_stats(out,'a_',a)
        for sec in [10,60,300,3600]:
            _window_stats(out,f'c{sec}_',c.loc[c['_rel'].ge(-sec)])
        for lo,hi,label in [(0,15,'a_early15_'),(0,30,'a_early30_'),(30,60,'a_last30_'),
                (45,60,'a_last15_'),(55,60,'a_last5_')]:
            _window_stats(out,label,a.loc[a['_rel'].ge(lo)&a['_rel'].le(hi)])
        _failure_features(out,f,c)
        _reserve_features(out,a)
        ct,at=_wallet_table(c),_wallet_table(a)
        combined=pd.concat([c,a],ignore_index=True,sort=False)
        wt=_wallet_table(combined)
        _concentration(out,'c_wallet_',ct)
        _concentration(out,'a_wallet_',at)
        _concentration(out,'all_wallet_',wt)
        out['executed_n']=len(c)+len(a)
        out['executed_sol']=c['_sol'].sum()+a['_sol'].sum()
        out['all_net_sol']=out.get('c_net_sol',0.)+out.get('a_net_sol',0.)
        out['curve_to_amm_trade_ratio']=_div(len(a),len(c))
        out['curve_to_amm_sol_ratio']=_div(a['_sol'].sum(),c['_sol'].sum())
        if len(c) and len(a):
            out['migration_price_jump']=_div(a['_price'].iloc[0],c['_price'].iloc[-1])-1.
            out['snapshot_vs_curve_last']=_div(a['_price'].iloc[-1],c['_price'].iloc[-1])-1.
            out['curve_completion_gap_seconds']=a['_ts'].iloc[0]-c['_ts'].iloc[-1]
        out['snapshot_stale_seconds']=60.-a['_rel'].iloc[-1] if len(a) else 60.
        # Flow acceleration is normalized by window duration, avoiding raw count bias.
        for value in ['sol','n','buy_sol','net_sol']:
            out['a_acceleration_'+value]=_div(out.get('a_last15_'+value,0.)/15.,out.get('a_early15_'+value,0.)/15.)
            out['a_last5_share_'+value]=_div(out.get('a_last5_'+value,0.),out.get('a_'+value,0.))
            out['c_acceleration_'+value]=_div(out.get('c60_'+value,0.)/60.,out.get('c300_'+value,0.)/300.)
        cw=set(ct.index); aw=set(at.index); common=cw&aw
        out['wallet_carryover_n']=len(common)
        out['wallet_carryover_amm_share']=_div(len(common),len(aw))
        out['wallet_curve_retention_share']=_div(len(common),len(cw))
        if len(at):
            old=at.index.isin(cw)
            out['amm_new_wallet_buy_share']=_div(at.loc[~old,'buy_sol'].sum(),at['buy_sol'].sum())
            out['amm_curve_wallet_sell_share']=_div(at.loc[old,'sell_sol'].sum(),at['sell_sol'].sum())
            out['amm_curve_wallet_net_sol']=at.loc[old,'buy_sol'].sum()-at.loc[old,'sell_sol'].sum()
        if len(ct):
            held=(ct['buy_tok']-ct['sell_tok']).clip(lower=0)
            sold=at['sell_tok'].reindex(ct.index,fill_value=0.)
            out['curve_inventory_exit_share']=_div(np.minimum(sold,held).sum(),held.sum())
            for k in [3,10]:
                early=ct.sort_values('first_ts',kind='stable').head(k)
                early_sold=at['sell_tok'].reindex(early.index,fill_value=0.)
                early_held=(early['buy_tok']-early['sell_tok']).clip(lower=0)
                out[f'curve_early{k}_exit_share']=_div(np.minimum(early_sold,early_held).sum(),early_held.sum())
                whale=ct.nlargest(k,'buy_sol')
                whale_held=(whale['buy_tok']-whale['sell_tok']).clip(lower=0)
                whale_sold=at['sell_tok'].reindex(whale.index,fill_value=0.)
                out[f'curve_whale{k}_exit_share']=_div(np.minimum(whale_sold,whale_held).sum(),whale_held.sum())
        if len(a):
            earliest=a.loc[a['_rel'].le(3),'wallet'].unique()
            earlytab=at.reindex(earliest).dropna()
            out['amm_sniper_wallet_share']=_div(len(earlytab),len(at))
            out['amm_sniper_buy_share']=_div(earlytab['buy_sol'].sum(),at['buy_sol'].sum())
            out['amm_sniper_exit_ratio']=_div(earlytab['sell_tok'].sum(),earlytab['buy_tok'].sum())
            late=a.loc[a['_rel'].ge(45)]
            earlier=set(a.loc[a['_rel'].lt(45),'wallet'])
            out['amm_late_new_wallet_share']=_div(sum(w not in earlier for w in late['wallet'].unique()),len(late['wallet'].unique()))
            out['amm_late_new_buy_sol_share']=_div(late.loc[~late['wallet'].isin(earlier)&late['_buy'],'_sol'].sum(),late.loc[late['_buy'],'_sol'].sum())
        launch=creation_map.get(mint)
        if launch is not None:
            created=pd.to_numeric(launch.get('created_ts',np.nan),errors='coerce')
            if pd.notna(created) and created>mt+60:
                launch=None
        _launch_features(out,launch,mt)
        creator=str(launch.get('creator','')).replace('\x00','').replace('\\0','') if launch is not None else ''
        for name,table in [('curve',ct),('amm',at),('all',wt)]:
            if creator and creator in table.index:
                r=table.loc[creator]
                out[f'creator_{name}_buy_sol']=r['buy_sol']; out[f'creator_{name}_sell_sol']=r['sell_sol']
                out[f'creator_{name}_sell_buy_tok_ratio']=_div(r['sell_tok'],r['buy_tok'])
                out[f'creator_{name}_net_tok']=r['buy_tok']-r['sell_tok']
            else:
                out[f'creator_{name}_buy_sol']=0.; out[f'creator_{name}_sell_sol']=0.
                out[f'creator_{name}_sell_buy_tok_ratio']=0.; out[f'creator_{name}_net_tok']=0.
        out['creator_observed']=int(bool(creator) and creator in wt.index)
        migration=migration_map.get(mint)
        if migration is not None:
            mig_mt=pd.to_numeric(migration.get('mt',mt),errors='coerce')
            if pd.isna(mig_mt) or mig_mt<=mt+60:
                out['migration_sol']=float(pd.to_numeric(migration.get('sol_amount',0),errors='coerce'))/1e9
                out['migration_tok']=float(pd.to_numeric(migration.get('mint_amount',0),errors='coerce'))/1e6
                out['migration_fee_sol']=float(pd.to_numeric(migration.get('pool_migration_fee',0),errors='coerce'))/1e9
                out['amm_volume_per_migration_sol']=_div(out.get('a_sol',0),out.get('migration_sol',0))
                out['pool_depth_vs_migration']=_div(out.get('pool_sol_last',0),out.get('migration_sol',0))
        # Bound memory for causal cross-token wallet histories. One row per wallet/token.
        if len(wt):
            top=wt.assign(_gross=wt['buy_sol']+wt['sell_sol']).nlargest(20,'_gross')
            for r in top.itertuples():
                records.append({'mint':mint,'wallet':str(r.Index),'first_ts':float(r.first_ts),
                    'last_ts':float(r.last_ts),'buy_sol':float(r.buy_sol),'sell_sol':float(r.sell_sol),
                    'tok_net':float(r.buy_tok-r.sell_tok),'venue':'aggregate'})
        output.append(out)
    features=pd.DataFrame(output)
    if len(features):
        cols=[col for col in features.columns if col!='mint']
        values=features[cols].to_numpy(dtype=np.float32)
        values[~np.isfinite(values)]=np.nan
        numeric=pd.DataFrame(values,index=features.index,columns=cols)
        numeric.insert(0,'mint',features['mint'].to_numpy())
        features=numeric
    return features,records

def build_history_wallet_exposures(curve, amm, tokens):
    """Fast history-only pass: executed totals and exactly the same top20 exposures.

    Older days can initialize causal wallet state without extracting model features
    that no validation fold will use. All groupby operations run once per day.
    """
    universe=tokens[['mint','mt']].copy()
    universe['mint']=_clean_address(universe['mint'])
    if universe['mint'].duplicated().any():
        raise ValueError('tokens must have one row per mint')
    universe['mt']=pd.to_numeric(universe['mt'],errors='raise')
    c=_prepare_tape(curve,universe,True,keep_order=False,include_price=False)
    a=_prepare_tape(amm,universe,False,keep_order=False,include_price=False)
    f=c.loc[c['_failed'].astype(bool)]
    c=c.loc[~c['_failed'].astype(bool)]
    features=universe[['mint']].copy()
    for name,tape in [('c',c),('a',a)]:
        group=tape.groupby('mint',sort=False)
        features[name+'_n']=features['mint'].map(group.size()).fillna(0)
        features[name+'_sol']=features['mint'].map(group['_sol'].sum()).fillna(0)
    features['fail_n']=features['mint'].map(f.groupby('mint',sort=False).size()).fillna(0)
    features['executed_n']=features['c_n']+features['a_n']
    features['executed_sol']=features['c_sol']+features['a_sol']
    features['curve_missing']=(features['c_n']==0).astype(float)
    features['amm_missing']=(features['a_n']==0).astype(float)
    columns=['mint','wallet','_ts','_buy','_sol','_tok']
    d=pd.concat([c[columns],a[columns]],ignore_index=True)
    d=d.loc[d['wallet'].ne('')].copy()
    records=[]
    if len(d):
        buy=d['_buy'].to_numpy(bool)
        sol=d['_sol'].to_numpy(float); tok=d['_tok'].to_numpy(float)
        d['buy_sol']=sol*buy; d['sell_sol']=sol*(~buy)
        d['buy_tok']=tok*buy; d['sell_tok']=tok*(~buy)
        table=d.groupby(['mint','wallet'],sort=True).agg(
            buy_sol=('buy_sol','sum'),sell_sol=('sell_sol','sum'),
            buy_tok=('buy_tok','sum'),sell_tok=('sell_tok','sum'),
            first_ts=('_ts','min'),last_ts=('_ts','max')).reset_index()
        table['_gross']=table['buy_sol']+table['sell_sol']
        # The full pass resolves equal volume in lexical wallet order (np.unique).
        table=table.sort_values(['mint','_gross','wallet'],ascending=[True,False,True],kind='stable')
        table=table.groupby('mint',sort=False).head(20)
        position={m:i for i,m in enumerate(universe['mint'])}
        table['_mint_position']=table['mint'].map(position)
        table=table.sort_values('_mint_position',kind='stable')
        for r in table.itertuples(index=False):
            records.append({'mint':str(r.mint),'wallet':str(r.wallet),
                'first_ts':float(r.first_ts),'last_ts':float(r.last_ts),
                'buy_sol':float(r.buy_sol),'sell_sol':float(r.sell_sol),
                'tok_net':float(r.buy_tok-r.sell_tok),'venue':'aggregate'})
    for col in features.columns:
        if col!='mint':
            features[col]=features[col].astype('float32')
    return features,records

# Causal entity histories. Addresses are lookup keys only and are never model inputs.
import heapq
from collections import defaultdict, deque
import numpy as np
import pandas as pd

def build_history_features(feat, labels, creation, wallet_records, CFG=None):
    """Return one row/mint of strictly historical numeric features.

    At migration M, the decision is M+60. An outcome from migration P is read
    only after P+3660 <= M AND P <= floor(M/86400)*86400-7200.
    The latter mirrors the daily Kaggle mount: current-day test outcomes and the
    preceding two-hour training gap are unavailable. This also makes local
    validation histories match daily batch inference. Creation records are
    admitted only from already resolved, label-available historical tokens.
    Counts therefore describe prior resolved universe launches, not all pump.fun
    creations; future universe membership never enters an earlier row. Wallet participation is a top-wallet proxy, not
    ownership: transfers and wallets outside the retained tape summary are absent.
    No global fitted prior, full-data address frequency, or test outcome is used.
    """
    def cfg(name, default):
        return CFG.get(name, default) if isinstance(CFG, dict) else getattr(CFG, name, default)

    delay = max(3660, int(cfg('history_resolution_seconds', 3660)))
    shrink = float(cfg('history_entity_prior', 12.0))
    universe = feat[['mint', 'mt']].copy()
    universe['mint'] = universe['mint'].astype(str)
    universe['mt'] = pd.to_numeric(universe['mt'], errors='raise').astype('int64')
    if universe['mint'].duplicated().any():
        raise ValueError('History features require one feature row per mint.')
    universe = universe.sort_values(['mt', 'mint'], kind='stable')
    mint_mt = dict(zip(universe['mint'], universe['mt']))

    cr = creation.copy()
    for name in ['mint', 'creator', 'created_ts']:
        if name not in cr:
            cr[name] = np.nan
    cr = cr[['mint', 'creator', 'created_ts']].copy()
    cr['mint'] = cr['mint'].astype(str)
    cr['creator'] = cr['creator'].fillna('').astype(str).str.replace('\x00', '', regex=False)
    cr['created_ts'] = pd.to_numeric(cr['created_ts'], errors='coerce')
    cr = cr.drop_duplicates('mint', keep='first')
    creator_of = dict(zip(cr['mint'], cr['creator']))
    created_of = dict(zip(cr['mint'], cr['created_ts']))

    # Merge both venues and any repeated wallet records without double-counting
    # a wallet's historical association with the same token.
    cols = ['mint', 'wallet', 'first_ts', 'last_ts', 'buy_sol', 'sell_sol', 'tok_net']
    wr = pd.DataFrame() if wallet_records is None else wallet_records.copy()
    for name in cols:
        if name not in wr:
            wr[name] = '' if name in ['mint', 'wallet'] else 0.0
    wr = wr[cols].copy()
    wr['mint'] = wr['mint'].astype(str)
    wr['wallet'] = wr['wallet'].fillna('').astype(str).str.replace('\x00', '', regex=False)
    for name in cols[2:]:
        wr[name] = pd.to_numeric(wr[name], errors='coerce').fillna(0.0)
    wr = wr[wr['wallet'] != '']
    if len(wr):
        wr = wr.groupby(['mint', 'wallet'], sort=False, as_index=False).agg(
            first_ts=('first_ts', 'min'), last_ts=('last_ts', 'max'),
            buy_sol=('buy_sol', 'sum'), sell_sol=('sell_sol', 'sum'), tok_net=('tok_net', 'sum'))
    wallets_by_mint = {}
    for mint, g in wr.groupby('mint', sort=False):
        # Records must be snapshots, so observing a record from the future is an error.
        if mint in mint_mt and (g['last_ts'] > mint_mt[mint] + 60 + 1e-6).any():
            raise ValueError('A wallet record extends beyond its token snapshot.')
        wallets_by_mint[mint] = list(g[['wallet', 'buy_sol', 'sell_sol', 'tok_net']].itertuples(index=False, name=None))

    # State vector: count, hit3, hit5, hit10, downside, logfinal, logmax,
    # clipped final multiple, finish >= entry. Sums are updated only on resolution.
    D = 9
    z = lambda: np.zeros(D, dtype=np.float64)
    creator_state, wallet_state = defaultdict(z), defaultdict(z)
    global_state = z()
    outcome_queue = []
    lab = labels[['mint', 'mt', 'max_x', 'final_x']].copy()
    lab['mint'] = lab['mint'].astype(str)
    for name in ['mt', 'max_x', 'final_x']:
        lab[name] = pd.to_numeric(lab[name], errors='coerce')
    lab = lab.replace([np.inf, -np.inf], np.nan).dropna()
    if lab['mint'].duplicated().any():
        raise ValueError('Duplicate label mints would double-count history.')
    lab = lab[(lab['max_x'] >= 0) & (lab['final_x'] >= 0)]
    for index, (mint, mt, mx, fx) in enumerate(lab.itertuples(index=False, name=None)):
        vals = np.array([1, mx >= 3, mx >= 5, mx >= 10, fx < .5,
                         np.log1p(min(fx, 100)), np.log1p(min(mx, 100)),
                         min(fx, 10), fx >= 1], dtype=np.float64)
        heapq.heappush(outcome_queue, (int(mt) + delay, index, mint, vals))

    # All cross-token state is admitted at the label-availability boundary,
    # including non-target counts. This avoids future universe-membership hints.
    wallet_seen, wallet_last = defaultdict(int), {}
    creator_migrations = defaultdict(int)
    creator_launches = defaultdict(int)
    creator_recent_launches = defaultdict(lambda: deque(maxlen=2))
    windows = {'6h': 21600, '1d': 86400, '3d': 259200}
    recent_queues = {key: deque() for key in windows}
    recent_sums = {key: z() for key in windows}
    migration_queues = {key: deque() for key in ['1h', '6h', '1d']}
    migration_secs = {'1h': 3600, '6h': 21600, '1d': 86400}
    result = []

    def posterior(state, prior):
        return (state[1:] + shrink * prior) / (state[0] + shrink)

    def add_state(row, prefix, state, prior):
        p = posterior(state, prior)
        row[prefix + 'resolved_n'] = state[0]
        row[prefix + 'resolved_log_n'] = np.log1p(state[0])
        for name, value in zip(['hit3', 'hit5', 'hit10', 'downside', 'logfinal',
                                'logmax', 'final_clip10', 'finish_positive'], p):
            row[prefix + name] = value

    for mint, mt in universe.itertuples(index=False, name=None):
        now, snapshot = int(mt), int(mt) + 60
        day_start = now // 86400 * 86400
        # The daily file mount contains no outcomes inside this two-hour gap.
        knowledge_cutoff = min(now, day_start - 7200 + delay)
        while outcome_queue and outcome_queue[0][0] <= knowledge_cutoff:
            resolved_at, _, old_mint, vals = heapq.heappop(outcome_queue)
            global_state += vals
            creator = creator_of.get(old_mint, '')
            # A malformed future-dated creator record may not establish identity.
            if creator and created_of.get(old_mint, np.inf) <= resolved_at:
                creator_state[creator] += vals
                creator_migrations[creator] += 1
                creator_launches[creator] += 1
                previous = list(creator_recent_launches[creator])
                previous.append((created_of[old_mint], old_mint))
                creator_recent_launches[creator] = deque(sorted(previous)[-2:], maxlen=2)
            for wallet, *_ in wallets_by_mint.get(old_mint, []):
                wallet_state[wallet] += vals
                wallet_seen[wallet] += 1
                wallet_last[wallet] = resolved_at
            for q in migration_queues.values():
                q.append(resolved_at)
            for key in windows:
                recent_queues[key].append((resolved_at, vals))
                recent_sums[key] += vals
        for key, seconds in windows.items():
            q = recent_queues[key]
            while q and q[0][0] < now - seconds:
                _, vals = q.popleft()
                recent_sums[key] -= vals

        for key, q in migration_queues.items():
            while q and q[0] < now - migration_secs[key]:
                q.popleft()

        # Fixed weak prior, followed by the expanding *resolved past* only.
        # Log-target prior corresponds to final=.5 and maximum=1.5.
        seed_prior = np.array([.10, .05, .02, .5, np.log1p(.5),
                               np.log1p(1.5), 1.0, .3])
        global_prior = (global_state[1:] + 20 * seed_prior) / (global_state[0] + 20)
        row = {'mint': mint, 'h_resolved_total_n': global_state[0]}
        for name, value in zip(['hit3', 'hit5', 'hit10', 'downside', 'logfinal',
                                'logmax', 'final_clip10', 'finish_positive'], global_prior):
            row['h_market_all_' + name] = value
        for key in windows:
            s = recent_sums[key]
            row['h_market_' + key + '_resolved_n'] = s[0]
            p = (s[1:] + 15 * global_prior) / (s[0] + 15)
            for name, value in zip(['hit3', 'hit5', 'hit10', 'downside', 'logfinal',
                                    'logmax', 'final_clip10', 'finish_positive'], p):
                row['h_market_' + key + '_' + name] = value
        for key, q in migration_queues.items():
            row['h_resolved_universe_migrations_' + key] = len(q)

        creator = creator_of.get(mint, '')
        created = created_of.get(mint, np.inf)
        valid_creator = bool(creator) and np.isfinite(created) and created <= snapshot
        row['h_creator_missing'] = float(not valid_creator)
        c_state = creator_state.get(creator, z()) if valid_creator else z()
        add_state(row, 'h_creator_', c_state, global_prior)
        row['h_creator_prior_resolved_universe_launch_n'] = creator_launches.get(creator, 0) if valid_creator else 0
        row['h_creator_prior_resolved_migrations_n'] = creator_migrations.get(creator, 0) if valid_creator else 0
        row['h_creator_prior_resolved_launch_log_n'] = np.log1p(row['h_creator_prior_resolved_universe_launch_n'])
        previous_creations = [(t, m) for t, m in creator_recent_launches.get(creator, []) if m != mint]
        row['h_creator_seconds_since_other_launch'] = snapshot - previous_creations[-1][0] if valid_creator and previous_creations else np.nan
        row['h_creator_resolved_per_prior_launch'] = c_state[0] / max(1, row['h_creator_prior_resolved_universe_launch_n'])

        current = wallets_by_mint.get(mint, [])
        row['h_wallet_record_n'] = len(current)
        # Always emit the same schema, including when the first observed wallets
        # happen to occur in a later token that is removed for a causal audit.
        for name in ['seen_prior_share', 'resolved_prior_share', 'buyer_weight_resolved_share',
                     'buyer_weight_experienced_share', 'prior_seen_mean', 'prior_seen_max',
                     'prior_resolved_mean', 'prior_resolved_max', 'prior_resolved_buy_weighted']:
            row['h_wallet_' + name] = 0.0
        row['h_wallet_prior_seen_gap_min'] = np.nan
        for j, name in enumerate(['hit3', 'hit5', 'hit10', 'downside', 'logfinal',
                                  'logmax', 'final_clip10', 'finish_positive']):
            row['h_wallet_buy_weighted_' + name] = global_prior[j]
            row['h_wallet_netflow_weighted_' + name] = global_prior[j]
            if name in ['hit3', 'hit5', 'hit10', 'downside']:
                row['h_wallet_max_' + name] = global_prior[j]
                row['h_wallet_min_' + name] = global_prior[j]
                row['h_wallet_std_' + name] = 0.0
        add_state(row, 'h_top_buyer_', z(), global_prior)
        if current:
            states = np.stack([wallet_state.get(w, z()) for w, *_ in current])
            ps = (states[:, 1:] + shrink * global_prior) / (states[:, :1] + shrink)
            buys = np.maximum(0, np.array([x[1] for x in current], dtype=float))
            sells = np.maximum(0, np.array([x[2] for x in current], dtype=float))
            weights = np.sqrt(buys + .01)
            weights /= weights.sum()
            net_weights = np.maximum(buys - sells, 0) + .1 * buys + 1e-6
            net_weights /= net_weights.sum()
            seen = np.array([wallet_seen.get(w, 0) for w, *_ in current], dtype=float)
            gaps = np.array([snapshot - wallet_last[w] if w in wallet_last else np.nan for w, *_ in current])
            row['h_wallet_seen_prior_share'] = np.mean(seen > 0)
            row['h_wallet_resolved_prior_share'] = np.mean(states[:, 0] > 0)
            row['h_wallet_buyer_weight_resolved_share'] = np.sum(weights * (states[:, 0] > 0))
            row['h_wallet_buyer_weight_experienced_share'] = np.sum(weights * (states[:, 0] >= 3))
            row['h_wallet_prior_seen_mean'] = np.mean(seen)
            row['h_wallet_prior_seen_max'] = np.max(seen)
            row['h_wallet_prior_resolved_mean'] = np.mean(states[:, 0])
            row['h_wallet_prior_resolved_max'] = np.max(states[:, 0])
            row['h_wallet_prior_resolved_buy_weighted'] = np.sum(weights * states[:, 0])
            row['h_wallet_prior_seen_gap_min'] = np.nanmin(gaps) if np.isfinite(gaps).any() else np.nan
            for j, name in enumerate(['hit3', 'hit5', 'hit10', 'downside', 'logfinal',
                                      'logmax', 'final_clip10', 'finish_positive']):
                row['h_wallet_buy_weighted_' + name] = np.sum(weights * ps[:, j])
                row['h_wallet_netflow_weighted_' + name] = np.sum(net_weights * ps[:, j])
                if name in ['hit3', 'hit5', 'hit10', 'downside']:
                    row['h_wallet_max_' + name] = np.max(ps[:, j])
                    row['h_wallet_min_' + name] = np.min(ps[:, j])
                    row['h_wallet_std_' + name] = np.std(ps[:, j])
            top = int(np.argmax(buys))
            add_state(row, 'h_top_buyer_', states[top], global_prior)
        else:
            row['h_wallet_seen_prior_share'] = 0.0
            row['h_wallet_resolved_prior_share'] = 0.0
        result.append(row)

    out = pd.DataFrame(result)
    if not len(out):
        return pd.DataFrame({'mint': pd.Series(dtype=str)})
    # Stable schema even when an early day has no retained wallet records.
    numeric = out.columns.drop('mint')
    out[numeric] = out[numeric].astype(np.float32)
    return feat[['mint']].assign(mint=lambda d: d['mint'].astype(str)).merge(out, on='mint', how='left', validate='one_to_one')

def test_history_causality():
    """Audit future deletion, daily batch labels, gap and schema stability."""
    day = 10 * 86400
    f = pd.DataFrame({'mint': ['a', 'b', 'c', 'd', 'e'],
                      'mt': [day+1000, day+5000, day+85000, day+87400, day+200000]})
    l = f.assign(max_x=[8., 1., 4., 50., 10.], final_x=[2., .1, 1., 10., 3.])
    c = pd.DataFrame({'mint': f.mint, 'creator': ['x'] * 5,
                      'created_ts': f.mt - 500})
    w = pd.DataFrame({'mint': f.mint, 'wallet': ['w'] * 5,
                      'first_ts': f.mt, 'last_ts': f.mt + 59,
                      'buy_sol': [2.] * 5, 'sell_sol': [0.] * 5, 'tok_net': [5.] * 5})
    full = build_history_features(f, l, c, w)
    early = build_history_features(f.iloc[:4], l.iloc[:4], c.iloc[:4], w.iloc[:4])
    pd.testing.assert_frame_equal(full.iloc[:4].reset_index(drop=True), early,
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    changed = l.copy()
    changed.loc[changed.mint.isin(['c', 'd', 'e']), ['max_x', 'final_x']] = [100., 100.]
    audit = build_history_features(f, changed, c, w)
    pd.testing.assert_frame_equal(full.iloc[:4], audit.iloc[:4],
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    assert full.loc[2, 'h_creator_resolved_n'] == 0  # Same-day labels never admitted.
    assert full.loc[3, 'h_creator_resolved_n'] == 2  # c is in previous day's 2h gap.
    assert full.loc[3, 'h_wallet_prior_resolved_max'] == 2
    assert full.loc[3, 'h_creator_prior_resolved_universe_launch_n'] == 2
    assert full.loc[4, 'h_creator_resolved_n'] == 4
    # A future migrating token created long ago must not change earlier counts.
    long_before = c.copy()
    long_before.loc[long_before.mint == 'e', 'created_ts'] = day - 100000
    old_creation_full = build_history_features(f, l, long_before, w)
    pd.testing.assert_frame_equal(old_creation_full.iloc[:4], full.iloc[:4],
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    # No retained wallet in early rows must not make feature schema future-dependent.
    later_wallets = w.iloc[3:].copy()
    no_early = build_history_features(f, l, c, later_wallets)
    no_future = build_history_features(f.iloc[:3], l.iloc[:3], c.iloc[:3], later_wallets.iloc[:0])
    pd.testing.assert_frame_equal(no_early.iloc[:3].reset_index(drop=True), no_future,
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    assert all(pd.api.types.is_numeric_dtype(full[x]) for x in full if x != 'mint')
    return 'Causal history audit passed: daily label embargo, future deletion, unresolved labels, stable schema.'

from pathlib import Path
import gc
import json
import re
import time
import unicodedata
import numpy as np
import pandas as pd


def clean_addresses(frame):
    for col in ['mint', 'creator', 'wallet', 'signing_wallet', 'fee_payer',
                'base_token', 'quote_token', 'pool', 'user']:
        if col in frame:
            frame[col] = frame[col].astype('string').str.replace('\x00', '', regex=False).str.strip()
    return frame


def locate_data(explicit=None):
    if explicit:
        root = Path(explicit)
        if not root.exists():
            raise FileNotFoundError(root)
        return root
    candidates = []
    for base in [Path('/kaggle/input'), Path('data')]:
        if not base.exists():
            continue
        for f in base.rglob('train.csv'):
            if (f.parent / 'test.csv').exists():
                cols = set(pd.read_csv(f, nrows=0).columns)
                if {'mint', 'mt', 'max_x', 'final_x'} <= cols:
                    candidates.append(f.parent)
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise RuntimeError(f'Found {len(candidates)} competition roots: {candidates}. '
                           'Set CFG["DATA"] to the mounted competition directory.')
    return candidates[0]


def load_universe(root):
    train = clean_addresses(pd.read_csv(root / 'train.csv'))
    test = clean_addresses(pd.read_csv(root / 'test.csv'))
    sample = clean_addresses(pd.read_csv(root / 'sample_submission.csv'))
    archive_path = root / 'train_archive.csv'
    archive = clean_addresses(pd.read_csv(archive_path)) if archive_path.exists() else train.iloc[:0].copy()
    for frame in [train, archive]:
        assert {'mint', 'mt', 'max_x', 'final_x'} <= set(frame), 'Unexpected label schema'
        for col in ['mt', 'max_x', 'final_x']:
            frame[col] = pd.to_numeric(frame[col], errors='raise')
        assert frame['mint'].is_unique and frame[['mt', 'max_x', 'final_x']].notna().all().all()
        assert np.isfinite(frame[['mt', 'max_x', 'final_x']].to_numpy(dtype=float)).all()
        assert (frame[['max_x', 'final_x']] >= 0).all().all()
    assert test['mint'].is_unique and sample['mint'].is_unique
    test['mt'] = pd.to_numeric(test.mt, errors='raise').astype('int64')
    assert set(test.mint) == set(sample.mint)
    assert not set(train.mint) & set(test.mint)
    assert not set(archive.mint) & (set(train.mint) | set(test.mint))
    test_start = int(test.mt.min() // 86400 * 86400)
    assert train.mt.max() <= test_start - 7200, 'Training/test two-hour embargo is missing'
    assert train.mt.max() + 3660 < test_start, 'An unresolved label reaches the test day'
    labels = pd.concat([archive, train], ignore_index=True)
    universe = pd.concat([archive[['mint', 'mt']].assign(_split='archive'),
                          train[['mint', 'mt']].assign(_split='train'),
                          test[['mint', 'mt']].assign(_split='test')], ignore_index=True)
    universe['mt'] = universe.mt.astype('int64')
    creation = clean_addresses(pd.read_csv(root / 'pumpfun_token_creation.csv'))
    migrations = clean_addresses(pd.read_csv(root / 'pfamm_migrations.csv'))
    creation = creation[creation.mint.isin(universe.mint)].copy()
    migrations = migrations[migrations.mint.isin(universe.mint)].copy()
    if 'mt' not in migrations:
        migrations['mt'] = pd.to_datetime(migrations.block_time, utc=True).astype('int64') // 10**9
    # A mint can have several migration records. Use its actual labelled migration,
    # never an arbitrary later event or a future pool configuration.
    migrations = migrations.merge(universe[['mint', 'mt']].rename(columns={'mt': '_target_mt'}), on='mint')
    migrations = migrations[migrations.mt == migrations._target_mt].drop(columns='_target_mt')
    migrations = migrations.drop_duplicates(['mint', 'mt'], keep='first')
    creation = creation.sort_values('created_ts', kind='stable').drop_duplicates('mint', keep='first')
    print(f'{len(train):,} train | {len(archive):,} archive | {len(test):,} test tokens')
    return universe, labels, test, sample, creation, migrations


def find_partitions(root):
    found = {}
    for table in ['pumpfun_all_swaps', 'pumpswap_all_swaps']:
        for p in root.rglob(f'*{table}.parquet'):
            match = re.search(r'(?:day=|day_)(\d{4}-\d{2}-\d{2})', str(p))
            if match:
                key = (match.group(1), table)
                if key in found:
                    raise RuntimeError(f'Duplicate folder/flat partitions for {key}; attach one copy of the data.')
                found[key] = p
    return found


def read_projected(path, wanted):
    import pyarrow.parquet as pq
    schema = set(pq.ParquetFile(path).schema_arrow.names)
    required = {'mint', 'ts_rel', 'direction', 'sol', 'tok'}
    missing = required - schema
    if missing:
        raise ValueError(f'{path.name} lacks normalized fields {missing}')
    frame = pd.read_parquet(path, columns=[c for c in wanted if c in schema])
    return clean_addresses(frame)


def build_metadata_features(universe, creation, migrations):
    c = universe[['mint', 'mt']].merge(creation, on='mint', how='left', validate='one_to_one')
    if (pd.to_numeric(c.created_ts, errors='coerce') > c.mt + 60).any():
        raise AssertionError('Creation record from after decision time')
    out = c[['mint']].copy()
    numeric = ['bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance', 'gas_used',
               'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes',
               'creation_ix_index', 'pf_program_index', 'direct_pf_invocation', 'version',
               'mayhem_mode', 'is_cashback_enabled']
    for col in numeric:
        if col in c:
            values = c[col].replace({'True': 1, 'False': 0, 'true': 1, 'false': 0})
            out['l_' + col] = pd.to_numeric(values, errors='coerce')
    out['l_age_seconds'] = c.mt - pd.to_numeric(c.created_ts, errors='coerce')
    out['l_age_log1p'] = np.log1p(out.l_age_seconds.clip(lower=0))
    out['l_dev_sol'] = out.get('l_dev_balance', np.nan) / 1e9
    # bundled_buys is token base units; assume the standard pump.fun 1B supply.
    # Keep the raw value too, and do not reinterpret dev_balance as token holdings.
    out['l_bundled_supply_fraction_standard'] = out.get('l_bundled_buys', np.nan) / 1e15
    for field in ['name', 'symbol']:
        text = c.get(field, pd.Series('', index=c.index)).fillna('').astype(str)
        out[f'l_{field}_len'] = text.str.len()
        out[f'l_{field}_digits'] = text.str.count(r'\d')
        out[f'l_{field}_words'] = text.str.split().str.len()
        out[f'l_{field}_nonascii'] = text.map(lambda s: sum(ord(x) > 127 for x in s))
        out[f'l_{field}_upper_frac'] = text.map(lambda s: sum(x.isupper() for x in s) / max(len(s), 1))
        out[f'l_{field}_unique_frac'] = text.map(lambda s: len(set(s.lower())) / max(len(s), 1))
        out[f'l_{field}_emojiish'] = text.map(lambda s: sum(unicodedata.category(x) == 'So' for x in s))
    name = c.get('name', pd.Series('', index=c.index)).fillna('').astype(str).str.strip().str.lower()
    symbol = c.get('symbol', pd.Series('', index=c.index)).fillna('').astype(str).str.strip().str.lower()
    out['l_name_symbol_same'] = (name == symbol).astype(int)
    url = c.get('url', pd.Series('', index=c.index)).fillna('').astype(str)
    out['l_url_ipfs'] = url.str.contains('ipfs', case=False, regex=False).astype(int)
    out['l_url_arweave'] = url.str.contains('arweave', case=False, regex=False).astype(int)
    out['l_url_len'] = url.str.len()
    bundle = c.get('bundle_structure', pd.Series('', index=c.index)).fillna('').astype(str)
    out['l_bundle_chars'] = bundle.str.len()
    for pattern, label in [(r'\d+B2?:', 'buy'), (r'\d+S2?:', 'sell'), (r'\d+T:', 'transfer'),
                            (r'\d+GP:', 'gasprice'), (r'\d+ATA', 'ata')]:
        out[f'l_bundle_{label}_instructions'] = bundle.str.count(pattern)
    out['l_bundle_max_buy_token_units'] = bundle.map(
        lambda s: max([float(x) for x in re.findall(r'\d+B2?:(\d+):', s)] or [0]))
    out['l_bundle_sentinel_quote_limit'] = bundle.str.contains('18446744073709551615', regex=False).astype(int)
    out['l_bundle_transfer_unique_destinations'] = bundle.map(
        lambda s: len(set(re.findall(r'\d+T:([^: ]+):', s))))
    m = universe[['mint', 'mt']].merge(migrations, on=['mint', 'mt'], how='left', validate='one_to_one')
    for field in ['sol_amount', 'mint_amount', 'pool_migration_fee']:
        if field in m:
            out['l_migration_' + field] = pd.to_numeric(m[field], errors='coerce')
    out['l_migration_sol'] = out.get('l_migration_sol_amount', np.nan) / 1e9
    out['l_migration_initial_raw_ratio'] = out.get('l_migration_sol_amount', np.nan) / out.get('l_migration_mint_amount', np.nan)
    out['l_creation_missing'] = c.created_ts.isna().astype(int)
    hour = (universe.mt.to_numpy() % 86400) / 3600
    out['l_hour_sin'] = np.sin(2 * np.pi * hour / 24)
    out['l_hour_cos'] = np.cos(2 * np.pi * hour / 24)
    weekday = pd.to_datetime(universe.mt, unit='s', utc=True).dt.dayofweek
    out['l_weekday_sin'] = np.sin(2 * np.pi * weekday / 7)
    out['l_weekday_cos'] = np.cos(2 * np.pi * weekday / 7)
    return out.replace([np.inf, -np.inf], np.nan)

def extract_all_features(root, universe, labels, creation, migrations, cfg, outdir):
    partitions = find_partitions(root)
    if not partitions:
        raise FileNotFoundError('Full parquet trade tapes are required. The 00–03 sample CSVs '
                                'are previews only. Attach the competition data to Kaggle; '
                                'this notebook never substitutes samples for the train/test tape.')
    frames, wallets = [], []
    # Expensive path features are needed only from the first CV training window.
    # Older partitions still supply wallet exposures for long historical priors.
    lookback = int(cfg.get('model_lookback_days', 30))
    needed = max(5, int(cfg.get('tuning_days', 7))) + int(cfg.get('audit_days', 7))
    eligible = []
    for stamp in np.sort((labels.mt.astype('int64') // 86400 * 86400).unique()):
        count = ((labels.mt >= stamp - lookback * 86400) &
                 (labels.mt <= stamp - 7200) & (labels.mt + 3660 <= stamp)).sum()
        if count >= int(cfg.get('min_model_train_tokens', 1500)):
            eligible.append(int(stamp))
    full_start = eligible[-needed] - lookback * 86400 if len(eligible) >= needed else int(universe.mt.min() // 86400 * 86400)
    day_key = pd.to_datetime(universe.mt, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    started = time.monotonic()
    for day, tokens in universe.groupby(day_key, sort=True):
        cp = partitions.get((day, 'pumpfun_all_swaps'))
        ap = partitions.get((day, 'pumpswap_all_swaps'))
        if cp is None or ap is None:
            raise FileNotFoundError(f'Missing full trade partition on {day}: curve={cp}, amm={ap}')
        curve = read_projected(cp, CURVE_COLUMNS)
        amm = read_projected(ap, AMM_COLUMNS)
        mints = set(tokens.mint)
        curve = curve[curve.mint.isin(mints)].copy()
        amm = amm[amm.mint.isin(mints)].copy()
        if 'failed' not in curve:
            raise ValueError('Curve failed column required; do not count failed attempts as trades.')
        day_creation = creation[creation.mint.isin(mints)]
        day_migrations = migrations[migrations.mint.isin(mints)]
        history_only = int(pd.Timestamp(day, tz='UTC').timestamp()) < full_start
        if history_only:
            dfeat, exposure = build_history_wallet_exposures(curve, amm, tokens[['mint', 'mt']])
        else:
            dfeat, exposure = build_day_features(curve, amm, tokens[['mint', 'mt']], day_creation, day_migrations)
        dfeat['tape_history_only'] = float(history_only)
        assert dfeat.mint.is_unique
        if (dfeat['amm_missing'] > 0).any():
            raise ValueError(f'{day}: a universe token has no AMM snapshot rows; check attached tape version.')
        if (dfeat['executed_n'] < 100).any():
            raise ValueError(f'{day}: executed trade count below universe minimum; check complete tapes and version.')
        frames.append(dfeat)
        if isinstance(exposure, pd.DataFrame):
            wallets.append(exposure)
        elif exposure:
            wallets.append(pd.DataFrame(exposure))
        mode = 'wallet history' if history_only else 'full features'
        print(f'{day} [{mode}]: {len(tokens):4} tokens, curve {len(curve):,}, AMM {len(amm):,}; '
              f'elapsed {(time.monotonic()-started)/60:.1f} min')
        del curve, amm, dfeat
        gc.collect()
    tape = pd.concat(frames, ignore_index=True)
    exposure = pd.concat(wallets, ignore_index=True) if wallets else pd.DataFrame()
    feat = universe.merge(tape, on='mint', how='left', validate='one_to_one')
    meta = build_metadata_features(universe, creation, migrations)
    feat = feat.merge(meta, on='mint', how='left', validate='one_to_one')
    history = build_history_features(feat, labels, creation, exposure, cfg)
    feat = feat.merge(history, on='mint', how='left', validate='one_to_one')
    numeric = [c for c in feat.select_dtypes(include='number') if c != 'mt']
    feat[numeric] = feat[numeric].replace([np.inf, -np.inf], np.nan).astype('float32')
    feat.to_parquet(outdir / 'token_features.parquet', index=False)
    return feat, exposure

from pathlib import Path
import numpy as np
import pandas as pd


def load_probability_features(root, universe, labels, creation, migrations, cfg, outdir):
    mode = cfg.get('MODE', 'auto')
    if mode not in {'auto', 'cached', 'raw'}:
        raise ValueError('MODE must be auto, cached, or raw')
    if mode == 'raw':
        features, exposures = extract_all_features(root, universe, labels, creation, migrations, cfg, outdir)
        return features
    expected = universe[['mint', 'mt']].astype({'mint':str, 'mt':'int64'}).sort_values('mint').reset_index(drop=True)
    paths = [Path(cfg['FEATURE_CACHE'])] if cfg.get('FEATURE_CACHE') else []
    if not paths:
        for base in [Path('/kaggle/input'), Path('data')]:
            if base.exists():
                paths.extend(sorted(base.rglob('token_features.parquet')))
    fresh = None
    for path in paths:
        feature = pd.read_parquet(path)
        if not {'mint', 'mt', 'a_sol', 'c_n', 'h_wallet_buy_weighted_hit5'}.issubset(feature):
            print('Cache has another feature schema:', path)
            continue
        keys = feature[['mint', 'mt']].astype({'mint':str, 'mt':'int64'}).sort_values('mint').reset_index(drop=True)
        if feature.mint.duplicated().any() or not keys.equals(expected):
            print('Cache belongs to another daily universe; not using it:', path)
            continue
        if fresh is None:
            fresh = build_history_features(universe, labels, creation, pd.DataFrame(), cfg)
        columns = [c for c in fresh if c.startswith(('h_creator_', 'h_market_'))]
        if not set(columns).issubset(feature):
            continue
        a = feature.set_index('mint').loc[universe.mint, columns].to_numpy(float)
        b = fresh.set_index('mint').loc[universe.mint, columns].to_numpy(float)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True):
            print('Cache histories use different labels; not using it:', path)
            continue
        first_day = int(np.sort((labels.mt // 86400 * 86400).unique())[-14])
        if 'tape_history_only' in feature:
            needed = feature.mt >= first_day - 30*86400
            if feature.loc[needed, 'tape_history_only'].fillna(1).gt(0).any():
                print('Cache lacks complete validation-window tape features:', path)
                continue
        assert not {'max_x','final_x','finalx','win','pnl_take'}.intersection(feature)
        return feature
    if mode == 'cached':
        raise FileNotFoundError('No matching feature cache. The old cache is only valid for its daily token set. '
                                'Attach the matching token_features.parquet or set MODE="auto" to rebuild from '
                                'the mounted competition tapes. No zero-filled submission was created.')
    print('NO MATCHING CACHE: rebuilding from the mounted raw competition tapes. '
          'This full step previously took 37–50 minutes on Kaggle; cached runs avoid it.', flush=True)
    features, exposures = extract_all_features(root, universe, labels, creation, migrations, cfg, outdir)
    return features

"""Independent target classifiers, following the supplied 7.9-LB example.

The historical leaderboard score belongs to the example, not to this revision.
"""
from pathlib import Path
import json, time, gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss


def realised_payoff(mx, fx, tp):
    mx, fx, tp = np.asarray(mx), np.asarray(fx), np.asarray(tp)
    return np.where(tp == 0, 0., np.where(mx >= tp, tp - 1.3, np.maximum(fx - 1.3, -1.)))


def probability_features(features):
    """Snapshot-local features and histories; no raw identity/date inputs."""
    f = features.copy()
    # Relative skill removes the common historical-market component of the
    # smoothed wallet statistics, without pretending to recover raw wallet data.
    for target in ['hit3', 'hit5', 'hit10', 'logmax', 'finish_positive']:
        baseline = 'h_market_all_' + target
        for prefix in ['h_wallet_buy_weighted_', 'h_wallet_netflow_weighted_', 'h_top_buyer_', 'h_creator_']:
            name = prefix + target
            if name in f and baseline in f:
                f['relative_' + name] = f[name] - f[baseline]
    forbidden = {'mint', 'mt', '_split', 'max_x', 'final_x', 'finalx', 'win', 'pnl_take', 'tape_history_only'}
    columns = [c for c in f if c not in forbidden and pd.api.types.is_numeric_dtype(f[c])
               and not c.startswith(('h_market_', 'h_resolved_'))]
    return f.set_index('mint'), columns


def reach_classifier(level, seed, cfg):
    high = level >= 10
    return lgb.LGBMClassifier(
        objective='binary', n_estimators=cfg.get('trees', 220), learning_rate=.04,
        num_leaves=7 if high else 15, min_child_samples=40 if high else 60,
        subsample=.8, subsample_freq=1, colsample_bytree=.7,
        reg_alpha=.5, reg_lambda=6., max_bin=127,
        n_jobs=cfg.get('threads', 4), random_state=seed,
        verbosity=-1, deterministic=True, force_col_wise=True)


def select_probability_features(f, cols, ref, cfg):
    # Both unsupervised redundancy removal and supervised selection see only
    # the training rows before the FIRST probability-validation day.
    x = f.loc[ref.mint, cols].replace([np.inf, -np.inf], np.nan).astype('float32')
    good = (x.notna().mean() >= .02) & (x.nunique(dropna=True) > 1)
    cols = list(good[good].index)
    x = x[cols]
    corr = x.rank(pct=True).corr().abs().to_numpy()
    dropped, keep = set(), []
    for i in np.argsort(x.isna().mean().to_numpy(), kind='stable'):
        if i in dropped:
            continue
        keep.append(i)
        dropped.update(int(j) for j in np.flatnonzero(corr[i] > .98) if j != i)
    cols = [cols[i] for i in sorted(keep)]
    x = x[cols]
    gains = np.zeros(len(cols))
    for level in [3., 5.]:
        model = reach_classifier(level, cfg['seed'], cfg)
        model.fit(x.to_numpy(), (ref.max_x.to_numpy() >= level).astype('uint8'))
        g = model.booster_.feature_importance(importance_type='gain')
        gains += g / max(g.sum(), 1e-12)
    n = min(cfg.get('max_features', 90), len(cols))
    chosen = set(np.argsort(-gains, kind='stable')[:n])
    selected = [c for i, c in enumerate(cols) if i in chosen]
    importance = pd.DataFrame({'feature': cols, 'pilot_gain': gains,
                               'selected': [c in selected for c in cols]})
    return selected, importance.sort_values('pilot_gain', ascending=False)


def fit_predict_reach(Xtr, labels, Xva, grid, cfg):
    all_p = []
    for offset in cfg.get('ensemble_seeds', [0, 17]):
        pred = np.empty((len(Xva), len(grid)))
        for j, level in enumerate(grid):
            y = (labels.max_x.to_numpy() >= level).astype('uint8')
            if y.sum() < 10 or y.sum() == len(y):
                pred[:, j] = y.mean()
                continue
            model = reach_classifier(level, cfg['seed'] + offset + j, cfg)
            model.fit(Xtr, y)
            pred[:, j] = model.booster_.predict(Xva)
        all_p.append(pred)
    p = np.minimum.accumulate(np.mean(all_p, axis=0), axis=1)
    held = np.maximum(labels.final_x.to_numpy() - 1.3, -1.)
    miss = np.array([held[labels.max_x.to_numpy() < level].mean()
                     if (labels.max_x.to_numpy() < level).any() else -1. for level in grid])
    return p, miss


def fit_predict_conditional_miss(Xtr, labels, Xva, grid, cfg):
    """Mean terminal recovery conditional on NOT reaching the chosen TP.

    The 6.67892 example supplied this structural improvement over a constant
    recovery. Squared loss estimates a mean; Huber loss estimates a different
    functional and is inappropriate for expected trading profit.
    """
    def expand(x):
        levels = np.tile(grid, len(x))
        return np.column_stack([np.repeat(x, len(grid), axis=0), levels, np.log(levels)]), levels
    train, levels = expand(Xtr)
    maximum = np.repeat(labels.max_x.to_numpy(), len(grid))
    missed = maximum < levels
    payoff = np.repeat(np.maximum(labels.final_x.to_numpy()-1.3, -1.), len(grid))
    # Trimmed maximum can exclude a terminal outlier. Conservatively cap the
    # training target only; score original outcomes without a cap.
    payoff = np.minimum(payoff, levels-1.3)
    valid, _ = expand(Xva)
    preds = []
    for offset in cfg.get('ensemble_seeds', [0,17]):
        model = lgb.LGBMRegressor(
            objective='regression', n_estimators=160, learning_rate=.04,
            num_leaves=7, max_depth=3, min_child_samples=200,
            subsample=.8, subsample_freq=1, colsample_bytree=.7,
            reg_alpha=1., reg_lambda=20., max_bin=63,
            n_jobs=cfg.get('threads',4), random_state=cfg['seed']+offset+100,
            verbosity=-1, deterministic=True, force_col_wise=True)
        model.fit(train[missed].astype('float32'), payoff[missed])
        preds.append(model.booster_.predict(valid.astype('float32')).reshape(len(Xva), len(grid)))
    return np.clip(np.mean(preds,axis=0), -1., grid[None,:]-1.3)


def fit_probability_calibration(raw, mx, grid):
    calibrators = []
    for j, level in enumerate(grid):
        y = (np.asarray(mx) >= level).astype('uint8')
        if y.sum() < 25 or (1-y).sum() < 25:
            calibrators.append(None)
            continue
        p = np.clip(raw[:, j], 1e-5, 1-1e-5)
        z = np.log(p / (1-p))[:, None]
        model = LogisticRegression(C=1., max_iter=500).fit(z, y)
        # A negative calibration slope would reverse the learned ranking.
        # Use identity instead of exporting an anti-model from a tiny tail.
        calibrators.append(model if model.coef_[0, 0] > 0 else None)
    return calibrators


def apply_probability_calibration(calibrators, p):
    result = p.copy()
    for j, model in enumerate(calibrators):
        if model is not None:
            q = np.clip(p[:, j], 1e-5, 1-1e-5)
            result[:, j] = model.predict_proba(np.log(q/(1-q))[:, None])[:, 1]
    return np.minimum.accumulate(result, axis=1)


def probability_actions(p, miss, grid, min_ev):
    ev = p * (grid[None, :] - 1.3) + (1-p) * miss
    best = np.argmax(ev, axis=1)
    best_ev = ev[np.arange(len(ev)), best]
    return np.where(best_ev >= min_ev, grid[best], 0.), best_ev, ev


def atomic_submission(sample, test, tp, output):
    """Exact IDs/order, legal targets, atomic write; never fill missing decisions with 0."""
    assert len(tp) == len(sample) == len(test)
    assert sample.mint.is_unique and set(sample.mint) == set(test.mint)
    sub = pd.DataFrame({'mint': sample.mint.to_numpy(), 'tp': np.asarray(tp, float)})
    assert np.isfinite(sub.tp).all()
    assert ((sub.tp == 0) | sub.tp.between(3, 100)).all()
    temp = Path(str(output) + '.tmp')
    sub.to_csv(temp, index=False)
    readback = pd.read_csv(temp)
    assert list(readback) == ['mint', 'tp']
    assert readback.mint.tolist() == sample.mint.tolist()
    np.testing.assert_allclose(readback.tp, sub.tp, rtol=1e-12, atol=1e-12)
    temp.replace(output)
    return sub

def run_probability_pipeline(features, labels, test, sample, cfg, outdir):
    started = time.monotonic()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    grid = np.asarray(cfg.get('tp_grid', [3., 4., 5., 7., 10., 15.]), float)
    min_ev = float(cfg.get('min_ev', .1))
    assert np.all(np.diff(grid) > 0) and grid.min() >= 3 and grid.max() <= 100
    assert min_ev >= 0
    days = np.sort((labels.mt // 86400 * 86400).unique())[-14:]
    assert len(days) == 14
    calibration_end = int(days[7] - 7200)
    assert not set(labels.mint) & set(test.mint)
    assert features.mint.is_unique and labels.mint.is_unique
    assert set(labels.mint) | set(test.mint) <= set(features.mint)
    f, cols = probability_features(features)
    ref = labels[(labels.mt >= days[0] - 30*86400) & (labels.mt <= days[0] - 7200)].sort_values('mt')
    assert len(ref) >= cfg.get('min_train', 1500)
    cols, importance = select_probability_features(f, cols, ref, cfg)
    importance.to_csv(out/'probability_feature_selection.csv', index=False)
    X = f[cols].replace([np.inf, -np.inf], np.nan).astype('float32')
    print('Probability model:', len(cols), 'features;', len(cfg.get('ensemble_seeds', [0,17])),
          'seeds; fixed EV margin', min_ev, flush=True)
    parts, probabilities, missed, integrity = [], [], [], []
    for day in days:
        tick = time.monotonic()
        tr = labels[(labels.mt >= day - 30*86400) & (labels.mt <= day - 7200)
                    & (labels.mt + 3660 <= day)].sort_values('mt')
        va = labels[(labels.mt // 86400 * 86400) == day].sort_values('mt')
        assert len(tr) >= cfg.get('min_train', 1500) and len(va)
        train_x, valid_x = X.loc[tr.mint].to_numpy(), X.loc[va.mint].to_numpy()
        p, global_held = fit_predict_reach(train_x, tr, valid_x, grid, cfg)
        held = fit_predict_conditional_miss(train_x, tr, valid_x, grid, cfg)
        probabilities.append(p); missed.append(held)
        parts.append(va.assign(fold_day=day, stage='calibration' if day < days[7] else 'evaluation'))
        integrity.append({'day': int(day), 'training_rows': len(tr), 'validation_rows': len(va),
                          'latest_training_mt': int(tr.mt.max()),
                          'latest_training_resolution': int((tr.mt + 3660).max())})
        print('Probability walk-forward', pd.to_datetime(day, unit='s').date(), len(tr), '/', len(va),
              round(time.monotonic()-tick, 1), 'seconds', flush=True)
        gc.collect()
    oof = pd.concat(parts, ignore_index=True)
    raw = np.concatenate(probabilities); held = np.concatenate(missed)
    calibration = (oof.stage == 'calibration') & (oof.mt <= calibration_end)
    evaluation = oof.stage == 'evaluation'
    assert calibration.any() and evaluation.any()
    calibrators = fit_probability_calibration(raw[calibration], oof.loc[calibration, 'max_x'], grid)
    p = apply_probability_calibration(calibrators, raw)
    tp, score, ev = probability_actions(p, held, grid, min_ev)
    oof['tp'] = tp; oof['score'] = score
    oof['pnl'] = realised_payoff(oof.max_x, oof.final_x, tp)
    oof['take'] = tp > 0; oof['hit'] = (tp > 0) & (oof.max_x >= tp)
    oof['utc_day'] = pd.to_datetime(oof.fold_day, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    metrics = []
    for j, t in enumerate(grid):
        y = (oof.loc[evaluation, 'max_x'].to_numpy() >= t).astype('uint8')
        metrics.append({'tp': float(t), 'evaluation_positive_rate': float(y.mean()),
                        'evaluation_auc': float(roc_auc_score(y, p[evaluation, j])) if 0 < y.mean() < 1 else None,
                        'evaluation_brier': float(brier_score_loss(y, p[evaluation, j]))})
        oof[f'raw_p_reach_{t:g}'] = raw[:, j]
        oof[f'p_reach_{t:g}'] = p[:, j]
        oof[f'mean_miss_{t:g}'] = held[:, j]
    daily = oof.groupby(['utc_day', 'stage']).agg(tokens=('mint', 'size'), takes=('take', 'sum'),
                                                 hits=('hit', 'sum'), pnl=('pnl', 'sum')).reset_index()
    daily['skip_all_pnl'] = 0.
    print('HISTORICAL DAILY RESULTS\n' + daily.to_string(index=False), flush=True)
    # Margin .1 comes from the supplied example, not a search of these later labels.
    # A small validation set never globally overrides individual positive-EV decisions.
    # Conversely there is no minimum number of purchases or negative-EV fallback.
    test_start = int(test.mt.min() // 86400 * 86400)
    tr = labels[(labels.mt >= test_start-30*86400) & (labels.mt <= test_start-7200)
                & (labels.mt+3660 <= test_start)].sort_values('mt')
    ordered = sample[['mint']].merge(test[['mint', 'mt']], how='left', on='mint', validate='one_to_one')
    assert ordered.mt.notna().all() and len(tr) >= cfg.get('min_train', 1500)
    train_x, test_x = X.loc[tr.mint].to_numpy(), X.loc[ordered.mint].to_numpy()
    raw_test, global_held_test = fit_predict_reach(train_x, tr, test_x, grid, cfg)
    held_test = fit_predict_conditional_miss(train_x, tr, test_x, grid, cfg)
    p_test = apply_probability_calibration(calibrators, raw_test)
    tp_test, score_test, ev_test = probability_actions(p_test, held_test, grid, min_ev)
    diagnostic = ordered.assign(tp=tp_test, estimated_ev=score_test)
    for j, t in enumerate(grid):
        diagnostic[f'p_reach_{t:g}'] = p_test[:, j]
        diagnostic[f'ev_tp{t:g}'] = ev_test[:, j]
    diagnostic.to_csv(out/'probability_test_decisions.csv', index=False)
    oof.to_csv(out/'probability_walk_forward.csv', index=False)
    daily.to_csv(out/'probability_daily.csv', index=False)
    pd.DataFrame(integrity).to_csv(out/'probability_fold_integrity.csv', index=False)
    pd.DataFrame(metrics).to_csv(out/'probability_metrics.csv', index=False)
    eval_daily = daily[daily.stage == 'evaluation']
    summary = {'model': 'independent_target_classifiers_and_conditional_mean_recovery', 'min_ev': min_ev,
               'calibration_end_mt': calibration_end,
               'evaluation_pnl': float(eval_daily.pnl.sum()), 'evaluation_takes': int(eval_daily.takes.sum()),
               'evaluation_positive_days': int((eval_daily.pnl > 0).sum()),
               'test_day': str(pd.to_datetime(test_start, unit='s').date()),
               'test_tokens': len(test), 'test_takes': int((tp_test > 0).sum()),
               'features': cols, 'final_training_rows': len(tr),
               'runtime_seconds': round(time.monotonic()-started, 2),
               'test_score': None,
               'limitation': 'Historical October dates were reused during earlier development. '
                             'These are exploratory temporal results; leaderboard score is unknown.'}
    (out/'probability_summary.json').write_text(json.dumps(summary, indent=2))
    print('DECISION SUMMARY', {k: v for k,v in summary.items() if k != 'features'}, flush=True)
    if not (tp_test > 0).any():
        raise RuntimeError('No test token clears the fixed positive-EV threshold. '
                           'Diagnostics were saved; no all-zero submission is being written. '
                           'This is a model decision, not proof that the leaderboard score is zero.')
    sub = atomic_submission(sample, test, tp_test, out/'submission.csv')
    print('SUBMISSION READY:', out/'submission.csv', '| buys:', int((sub.tp > 0).sum()),
          '| targets:', sub.loc[sub.tp > 0, 'tp'].value_counts().sort_index().to_dict(), flush=True)
    return sub

# Preserve a previous file under a different name before starting a fresh run.
# If this run fails, an old safety CSV cannot masquerade as the current result.
if (OUT/'submission.csv').exists():
    (OUT/'submission.csv').replace(OUT/'submission.previous.csv')
np.testing.assert_allclose(realised_payoff([10,10,10,1],[.5,.5,.5,.01],[0,5,20,3]),[0,3.7,-.8,-1])
print(test_history_causality())
DATA=locate_data(CFG['DATA'])
universe,labels,test,sample,creation,migrations=load_universe(DATA)
print('TEST UTC DAY:',pd.to_datetime(test.mt.min(),unit='s',utc=True).date(),'| tokens:',len(test))
features=load_probability_features(DATA,universe,labels,creation,migrations,CFG,OUT)
submission=run_probability_pipeline(features,labels,test,sample,CFG,OUT)

summary=json.loads((OUT/'probability_summary.json').read_text())
display(pd.read_csv(OUT/'probability_daily.csv'))
display(pd.read_csv(OUT/'probability_metrics.csv'))
print('EXPLORATORY HISTORICAL PnL:',summary['evaluation_pnl'],
      '| trades:',summary['evaluation_takes'],'| positive days:',summary['evaluation_positive_days'],'/ 7')
print('TEST BUYS:',summary['test_takes'],'/',summary['test_tokens'])
print('LEADERBOARD SCORE: unknown; no test outcomes have been accessed.')
if summary['evaluation_pnl']<=0:
    print('Historical evaluation is negative. This policy has not demonstrated a profitable edge.')
print('READY FILE:',OUT/'submission.csv')
print('TOTAL MINUTES:',round((time.monotonic()-STARTED)/60,2))
display(submission[submission.tp>0])
```


# parrot_full_feature

## markdown
# 2 · Full feature model

The heavy version. Notebook 1 used five numbers that were already in the CSVs; this one reads
the tape — every curve trade and the first sixty seconds on the pool — and builds the whole
stack:

* **twenty tape features** per token, each one a sentence of market structure (depth, who is
  buying, whether money is still arriving, where the price sits when you decide);
* **twenty launch features** from the creation transaction (bundle, deployer's share, tooling
  fingerprint);
* **wallet reputation** — which early buyers have been early on winners before — built under
  the one-hour resolution rule so that it is a legal feature and not a leak;
* a **two-stage cascade**: first exclude what is going to die, then rank what is left.

And the same honest protocol as everywhere else in this series: one fold per training day,
embargoed, judged by the competition's own PnL. Nothing here is above the line by a wide
margin, and the last section says so. It is a map of where the signal is, not a recipe.
## Tape features

Read one day at a time, only the columns needed. The curve tape also contains reverted
transactions (`failed = 1`, zero amounts) — they are dropped for every price or volume number
and counted separately as `curve_failed`, because a curve where half the buys bounced is a
crowded one, and that is information too.
## Launch features

Everything that was true before the token ever traded: how the creation transaction was built,
how much rode along in the bundle, what the deployer kept, the shape of the name. Slot and
creation time are deliberately left out — they encode the calendar, not the launch.
## Wallet reputation, built legally

Some wallets are consistently early on tokens that run. Their history is a legitimate feature
— but only the part that had *resolved* when your token migrated. A token that migrated twenty
minutes before yours has not finished its hour, so its outcome does not exist yet. The loop
below walks tokens in time order and commits a token's outcome into the wallet counters only
once that token is an hour old. Build it without that lag and you have a leak that scores
brilliantly here and dies in the league.
## The protocol

One fold per day over the last sixteen training days. Training data for a fold is every earlier
token whose hour had ended an hour before the fold's day began. The policy decides **each token on
its own**: buy at `tp = 5` if the model's score clears a threshold. The threshold is fixed before
the day starts — it is the score that the top *q* percent of the last five training days cleared,
measured with a model that had not seen those days. Nothing about the other tokens of the day
enters a decision: remove any row from `test.csv` and every other `tp` stays the same. (Ranking the
test day and buying its top slice would be simpler, and it is not a real-time rule — when an early
token migrates, the later ones do not exist yet.) Four depths, because the depth is the single
most important choice in this competition and it has to be shown, not tuned in secret.
## What this stack is and is not

**Reputation is the clear gain.** Six columns describing who was buying lift precision at the two
tightest depths by several points and multiply the total; that is the one effect in this notebook
larger than the noise. **The cascade is not.** Stacking the exclusion stage on top of the same
features lands within seed spread of the plain classifier — sometimes above it, sometimes below,
depending on the seed and the fold set. It is kept because the *shape* (exclude first, then score)
is the right one and because the submission below uses it; do not read the last two tables as an
ordering.

**The depth is nominal.** The threshold is set on the last five training days and then applied to
a day the model has not seen, so the number of buys per day floats — some days twice the nominal
share, some days none. That is what a per-token rule looks like, and it is the price of not
peeking at the rest of the day.

**None of it is far above the line.** Break-even precision at `tp = 5` is about 17%. The best
rows sit in the low-to-mid twenties at the tightest depths, on sixteen days and a few dozen
trades, with confidence intervals several points wide. A different random seed can reorder
these three configurations. Treat the table as a map of where the signal appears to be.

**The honest next step is not to tune it.** It is to send it to the league and watch whether the
ordering survives on days that have not happened yet. The pieces with the most room left are the
reputation (weight wallets by size and recency, shrink small samples toward the base rate) and
the exit — `tp = 5` for every token is a placeholder, and the Evaluation page explains why the
level matters as much as the choice of token.
## Submission

## code (trimmed)
```
import os, glob, gc, re, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

COST, WIN, EMBARGO, K = 0.3, 3600, 3600, 5
DATA = next(p for p in ['/kaggle/input/competitions/memecoins-pump-or-dump', 'data'] if os.path.exists(p))
train = pd.read_csv(f'{DATA}/train.csv'); test = pd.read_csv(f'{DATA}/test.csv')
train = train.rename(columns={'finalx': 'final_x'})            # older files used this name
for _d in (train, test):                                           # day = UTC day of the migration time
    _d['day'] = pd.to_datetime(_d.mt, unit='s').dt.strftime('%Y-%m-%d')

def pnl(tp, max_x, final_x, cost=COST):
    tp = np.asarray(tp, float)
    hit  = (max_x >= tp) & (tp > 0)
    held = np.maximum(final_x - 1 - cost, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - cost, held))

CURVE_COLS = ['failed', 'mint', 'ts_rel', 'tx_idx', 'direction', 'sol', 'new_price', 'wallet']
AMM_COLS   = ['mint', 'ts_rel', 'tx_idx', 'direction', 'sol', 'new_price', 'signing_wallet']
if os.path.exists(f'{DATA}/trades'):
    DAYS = [(d.split('=')[-1], f'{d}/pumpfun_all_swaps.parquet', f'{d}/pumpswap_all_swaps.parquet')
            for d in sorted(glob.glob(f'{DATA}/trades/day=*'))]
else:
    DAYS = [(os.path.basename(f)[4:14], f, f.replace('pumpfun_all_swaps', 'pumpswap_all_swaps'))
            for f in sorted(glob.glob(f'{DATA}/day_*_pumpfun_all_swaps.parquet'))]
print(f'{len(DAYS)} days of tape | train {len(train)} | test {len(test)}')
def tape_features(c, a):
    for df in (c, a):
        df['is_buy'] = df.direction.astype(str).str.upper().str.startswith('B').astype(np.int8)
        df['price']  = df.new_price          # pool price from reserves after the trade — never sol/tok of the trade
    a = a.sort_values('mint', kind='stable'); g = a.groupby('mint')      # rows arrive in chain order (slot, transaction, swap) — keep it, never re-sort by the second
    F = pd.DataFrame(index=g.size().index)
    # volume and participation in the first minute
    F['amm_n'] = g.size(); F['amm_sol'] = g.sol.sum(); F['amm_uw'] = g.wallet.nunique()
    F['trades_per_wallet'] = F.amm_n / F.amm_uw.replace(0, np.nan)
    ws = a.groupby(['mint', 'wallet']).sol.sum()
    F['amm_top1'] = ws.groupby('mint').max() / ws.groupby('mint').sum().replace(0, np.nan)
    # is money still arriving when you decide?
    late, early = a[a.ts_rel >= 45], a[a.ts_rel < 15]
    F['late_sol'] = late.groupby('mint').sol.sum()
    F['late_over_early'] = F.late_sol / early.groupby('mint').sol.sum().replace(0, np.nan)
    F['late_buyshare'] = late[late.is_buy == 1].groupby('mint').sol.sum() / F.late_sol.replace(0, np.nan)
    tail = a[a.ts_rel > 30]
    F['tail_buyshare'] = tail[tail.is_buy == 1].groupby('mint').sol.sum() / tail.groupby('mint').sol.sum().replace(0, np.nan)
    seen = early.groupby('mint').wallet.apply(set); lateW = late.groupby('mint').wallet.apply(set)
    F['fresh_wallets'] = pd.Series({m: len(s - seen.get(m, set())) for m, s in lateW.items()})
    # who is leaving: early buyers that already sold within the minute
    buyers = a[(a.ts_rel <= 15) & (a.is_buy == 1)].groupby('mint').wallet.apply(set)
    sellers = a[a.is_buy == 0].groupby('mint').wallet.apply(set)
    F['flip_rate'] = pd.Series({m: len(s & sellers.get(m, set())) / max(len(s), 1) for m, s in buyers.items()})
    buys = a[a.is_buy == 1]
    F['buy_max'] = buys.groupby('mint').sol.max()
    F['whale_buys'] = buys[buys.sol >= 5].groupby('mint').size().reindex(F.index).fillna(0)
    # price path inside the window
    F['p_first'] = g.price.first(); F['p_last'] = g.price.last(); F['p_max'] = g.price.max()
    F['ret60'] = F.p_last / F.p_first.replace(0, np.nan)
    F['runup'] = F.p_max / F.p_first.replace(0, np.nan)
    F['at_high'] = F.p_last / F.p_max.replace(0, np.nan)
    F['vol'] = a.assign(lp=np.log(a.price.replace(0, np.nan))).groupby('mint').lp.std()
    aa = a[a.price > 0].copy()
    aa['dlp'] = aa.groupby('mint').price.transform(lambda s: np.log(s).diff())
    aa['signed'] = np.where(aa.is_buy == 1, aa.sol, -aa.sol)
    aa = aa.dropna(subset=['dlp'])
    F['impact_per_sol'] = ((aa.signed * aa.dlp).groupby(aa.mint).sum()
                           / (aa.signed ** 2).groupby(aa.mint).sum().replace(0, np.nan))
    # the curve phase
    ok = c[c.failed == 0]
    F['curve_sol'] = ok.groupby('mint').sol.sum()
    F['curve_uw'] = ok.groupby('mint').wallet.nunique()
    F['curve_dur'] = -ok.groupby('mint').ts_rel.first()
    F['curve_failed'] = c[c.failed != 0].groupby('mint').size().reindex(F.index).fillna(0)
    F['migration_pop'] = F.p_first / ok.groupby('mint').price.last().replace(0, np.nan)
    return F.drop(columns=['p_first', 'p_last', 'p_max'])

t0 = time.time(); frames = []
for i, (day, cp, ap) in enumerate(DAYS, 1):
    c = pd.read_parquet(cp, columns=CURVE_COLS)
    a = pd.read_parquet(ap, columns=AMM_COLS).rename(columns={'signing_wallet': 'wallet'})
    frames.append(tape_features(c, a).reset_index().rename(columns={'index': 'mint'}))
    del c, a; gc.collect()
    if i % 10 == 0 or i == len(DAYS): print(f'  tape {i}/{len(DAYS)} ({time.time()-t0:.0f}s)', flush=True)
TAPE = pd.concat(frames, ignore_index=True)
cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv').drop_duplicates('mint')
name = cre.name.fillna('').astype(str); sym = cre.symbol.fillna('').astype(str)
bs = cre.bundle_structure.fillna('').astype(str)
M = pd.DataFrame({'mint': cre.mint})
M['name_len'] = name.str.len(); M['symbol_len'] = sym.str.len()
M['name_upper'] = name.apply(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
M['name_eq_symbol'] = (name.str.lower().str[:4] == sym.str.lower().str[:4]).astype(int)
M['bs_ops'] = bs.str.split().str.len(); M['bs_len'] = bs.str.len()
M['bs_buys'] = bs.apply(lambda s: len(re.findall(r'\dB\d', s)))
amt = bs.apply(lambda s: [int(x) for x in re.findall(r':(\d{6,})', s)])
M['bs_amt_sum'] = amt.apply(lambda v: float(np.sum(v)) if v else 0.0)
M['bs_amt_max'] = amt.apply(lambda v: float(np.max(v)) if v else 0.0)
for c_ in ['gas_used', 'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes',
           'creation_ix_index', 'pf_program_index', 'direct_pf_invocation', 'is_cashback_enabled',
           'bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance']:
    if c_ in cre.columns: M[c_] = pd.to_numeric(cre[c_], errors='coerce').values
M['token2022'] = (~cre.token_program.fillna('').astype(str).str.startswith('Tokenkeg')).astype(int)
M['created_ts'] = cre.created_ts.values

def prep(df):
    d = df.merge(TAPE, on='mint', how='left').merge(M, on='mint', how='left')
    d['age_s'] = d.mt - d.created_ts
    return d.sort_values('mt', kind='stable').reset_index(drop=True)      # stable: same-second tokens keep their order
TR, TE = prep(train), prep(test)
FE = [c for c in list(TAPE.columns) + list(M.columns) if c not in ('mint', 'created_ts')] + ['age_s']
print(f'{len(FE)} features | train {len(TR)} | test {len(TE)}')
AMM_MIN = ['mint', 'ts_rel', 'direction', 'sol', 'signing_wallet']
t0 = time.time(); edges = []
for _, _, ap in DAYS:
    a = pd.read_parquet(ap, columns=AMM_MIN).rename(columns={'signing_wallet': 'wallet'})
    a = a[a.direction.astype(str).str.upper().str.startswith('B') & (a.ts_rel <= 60)]
    edges.append(a.groupby(['mint', 'wallet'], as_index=False).sol.sum())
    del a; gc.collect()
E = pd.concat(edges, ignore_index=True)
print(f'{len(E):,} (token, wallet) edges, {E.wallet.nunique():,} wallets ({time.time()-t0:.0f}s)')

tok = pd.concat([train[['mint', 'mt', 'max_x']], test[['mint', 'mt']].assign(max_x=np.nan)],
                ignore_index=True).sort_values('mt', kind='stable').reset_index(drop=True)
E['wid'] = E.wallet.astype('category').cat.codes.astype(np.int64)
by_mint = {m: (g.wid.values, g.sol.values) for m, g in E.sort_values('mint', kind='stable').groupby('mint', sort=False)}
nW = int(E.wid.max()) + 1
appear = np.zeros(nW, np.int32); hit = np.zeros(nW, np.int32)
mts, mxs, mints = tok.mt.values, tok.max_x.values, tok.mint.values
REPF = ['w_known', 'w_hit_max', 'w_hit_mean', 'w_hit_top3', 'w_elite_n', 'w_elite_share']
out = np.full((len(tok), len(REPF)), np.nan); j = 0
for i in range(len(tok)):
    while j < len(tok) and mts[j] <= mts[i] - WIN:          # commit only tokens that have resolved
        if not np.isnan(mxs[j]):
            w = by_mint.get(mints[j])
            if w is not None:
                np.add.at(appear, w[0], 1)
                if mxs[j] >= K: np.add.at(hit, w[0], 1)
        j += 1
    w = by_mint.get(mints[i])
    if w is None: continue
    wid, sol = w; ap = appear[wid]; known = ap >= 3
    if known.sum() == 0:
        out[i] = [0, 0, 0, 0, 0, 0]; continue
    rate = hit[wid][known] / ap[known]
    elite = (ap >= 5) & (hit[wid] >= 1)
    out[i] = [int(known.sum()), float(rate.max()), float(rate.mean()),
              float(np.sort(rate)[-3:].mean()), int(elite.sum()),
              float(sol[elite].sum() / max(sol.sum(), 1e-9))]
REP = pd.DataFrame(out, columns=REPF); REP['mint'] = mints
TR = TR.merge(REP, on='mint', how='left'); TE = TE.merge(REP, on='mint', how='left')
ALL = FE + REPF
print(f'{len(FE)} base features + {len(REPF)} reputation features')
LGB = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=4)
SEEDS = [0, 1, 2, 3, 4]
days = sorted(TR.day.unique()); START = max(10, len(days) - 16)

HOLD = 5          # training days held back to set the buy threshold

def thresholds(predict, trn, qs):
    """Score levels cleared by the top q percent of tokens on the last HOLD training days, scored by a
    model fitted on the days before them. Fixed from training data only."""
    d = sorted(trn.day.unique())
    cal = trn[trn.day >= d[-HOLD]].reset_index(drop=True)
    old = trn[(trn.day < d[-HOLD]) & (trn.mt <= cal.mt.min() - WIN - EMBARGO)]
    p = np.asarray(predict(old, cal))
    return {q: float(np.quantile(p, 1 - q / 100)) for q in qs}

def walk(predict, qs=(0.5, 1, 2, 5)):
    rows = []
    for day in days[START:]:
        val = TR[TR.day == day]
        trn = TR[(TR.day < day) & (TR.mt <= val.mt.min() - WIN - EMBARGO)]
        if len(trn) < 1500 or len(val) < 50 or trn.day.nunique() <= HOLD + 5: continue
        v = val.reset_index(drop=True)
        thr = thresholds(predict, trn, qs)
        p = np.asarray(predict(trn, v))
        for q in qs:
            buy = p >= thr[q]                       # per-token decision against a fixed threshold
            tp = np.where(buy, K, 0.0)
            rows.append(dict(day=day, q=q, n=int(buy.sum()), hits=int((v.max_x.values[buy] >= K).sum()),
                             score=float(pnl(tp, v.max_x.values, v.final_x.values).sum())))
    return pd.DataFrame(rows)

def report(R, label):
    print(f'\n=== {label} ===')
    for q, g in R.groupby('q'):
        print(f'  depth {q:>4}% | {g.n.mean():5.1f}/day | precision {100*g.hits.sum()/max(g.n.sum(),1):5.2f}% '
              f'| total {g.score.sum():+7.1f} | green {int((g.score>0).sum())}/{len(g)}')
    return R

def binary(cols_):
    def f(trn, val):
        y = (trn.max_x.values >= K).astype(int)
        return np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(trn[cols_].astype(float), y)
                        .predict_proba(val[cols_].astype(float))[:, 1] for s in SEEDS], axis=0)
    return f

def cascade(cols_, kill=1.5):
    """Stage one: will it stay alive (max_x ≥ 1.5)? Stage two, on survivors: will it reach 5x?"""
    def f(trn, val):
        X, Xv = trn[cols_].astype(float), val[cols_].astype(float)
        alive = trn.max_x.values >= kill
        p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X, alive.astype(int))
                           .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        if alive.sum() < 500: return p_alive
        y2 = (trn.max_x.values[alive] >= K).astype(int)
        p2 = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X[alive], y2)
                      .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        return p_alive * p2
    return f

R1 = report(walk(binary(FE)),    'tape + launch features, binary target')
R2 = report(walk(binary(ALL)),   '+ wallet reputation')
R3 = report(walk(cascade(ALL)),  '+ reputation, two-stage cascade')
fig, ax = plt.subplots(figsize=(10, 3.4), dpi=130)
for R, lab in [(R1, 'features'), (R2, '+ reputation'), (R3, '+ cascade')]:
    g = R[R.q == 1.0].sort_values('day')
    ax.plot(g.day, g.score.cumsum(), marker='o', ms=3, lw=1.5, label=lab)
ax.axhline(0, color='#5f5e56', lw=1, ls='--')
ax.set_ylabel('cumulative PnL, depth 1%'); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax.tick_params(axis='x', labelrotation=45, labelsize=7)
plt.title('walk-forward, one fold per day — the line to beat is zero', fontsize=10)
plt.tight_layout(); plt.show()
Q = 1.0
model = cascade(ALL)
thr = thresholds(model, TR, (Q,))[Q]              # fixed from training before test is scored
p_te = np.asarray(model(TR, TE))
tp = np.where(p_te >= thr, K, 0.0)                # each test token decided on its own
pd.DataFrame({'mint': TE.mint, 'tp': tp}).to_csv('submission.csv', index=False)
print(f'submission.csv: {len(tp)} rows, buying {int((tp > 0).sum())} at tp={K}')
```


# parrot_minimal

## markdown
# 1 · Minimal submission

The shortest path from the data to a valid `submission.csv` written by a model.

What it does, in one breath: read the token list, count three things per token on the tapes, add
three numbers from the launch record, fit one small model to *"did this token reach 5x within the hour"*,
and on the test day buy every token whose score clears a threshold, with a sell target of 5x.
The threshold is fixed from training data before the test day is looked at, so each token is
decided on its own. Everything else in the competition is a refinement of some line below.

Two things it also does, because they are not optional:

* it **checks itself honestly** — one fold per day on the last week of training, each fold
  trained only on tokens whose outcome was already known an hour before that day started;
* it **writes the file in the exact shape the scorer expects** — one row per test token,
  `tp = 0` for everything it skips.
## The score, in four lines

You submit one number per token, `tp`. If the token's *sustained* maximum within the hour
(`max_x`) reaches `tp`, you earn `tp − 1 − 0.3` (the 0.3 is round-trip cost). If it does not, you
hold to the end of the hour and get `final_x − 1 − 0.3`, floored at losing the whole stake.
`tp = 0` means you did not buy, and scores exactly zero.
## Six features that cost almost nothing

`train.csv` and `test.csv` hold only the token list — `mint`, the migration time `mt`, and for
train the answers. Everything else comes from the tapes and the launch record. The cheapest
possible use of the tapes is to count rows:

| feature | meaning |
|---|---|
| `n_curve` | executed bonding-curve trades — how much attention the token had before migration |
| `n_failed` | reverted curve transactions — crowding, bots colliding |
| `n_pool` | pool trades in the first sixty seconds after migration |
| `age_s` | seconds from creation to migration — a curve filled in a minute vs. over a day |
| `dev_balance` | SOL in the deployer's wallet just before the creation transaction (lamports) |
| `bundled_buys` | how much was bought inside the launch bundle, before anyone else could |
## Honest check: the last seven training days, one at a time

For each day: train on every earlier token whose outcome was already resolved an hour before
the day began (`mt ≤ day_start − 3600 − 3600`), set the buy threshold from those training days
(about one percent of tokens clear it), then decide that day's tokens one by one.
This is the same shape as the real test — a day the model has never seen — so the numbers
below are the ones to believe, not anything measured on a random split.
Read that table before reading anything else. A few trades a day, most of them losing 1.3, a
few winning 3.7 — the sign of a week can flip on one token. Anything you build on top of this
has to be judged the same way: day by day, on days it has not seen, against the line
`tp = 0 → score 0`.
## The submission

Fit on all of training, fix the threshold from training, decide each test token, write the file.
## Where to go from here

* **Read the tape.** The two parquet files per day hold every trade of the curve phase and the
  first sixty seconds on the pool. Notebook 3 shows what in them separates the tokens that ran
  from the tokens that died; notebook 2 turns that into a full model.
* **Choose the exit.** `tp = 5` for everyone is a placeholder. The Evaluation page explains why
  the level matters as much as the choice of token.
* **Send it to the bot.** Kaggle scores one day; the league re-runs this notebook on every new
  day and that is where the standings come from. The Overview page has the details.

## code (trimmed)
```
import os, numpy as np, pandas as pd, lightgbm as lgb

DATA = next(p for p in ['/kaggle/input/competitions/memecoins-pump-or-dump', 'data'] if os.path.exists(p))
train = pd.read_csv(f'{DATA}/train.csv')
test  = pd.read_csv(f'{DATA}/test.csv')
cre   = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv',
                    usecols=['mint', 'created_ts', 'dev_balance', 'bundled_buys', 'bundle_size']).drop_duplicates('mint')
train = train.rename(columns={'finalx': 'final_x'})            # older files used this name
for _d in (train, test):                                           # day = UTC day of the migration time
    _d['day'] = pd.to_datetime(_d.mt, unit='s').dt.strftime('%Y-%m-%d')
print(f'train {len(train)} tokens over {train.day.nunique()} days · test {len(test)} tokens on {test.day.iloc[0]}')
COST, K = 0.3, 5.0

def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, float)
    hit  = (max_x >= tp) & (tp > 0)
    held = np.maximum(final_x - 1 - COST, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - COST, held))
def tape(day, table):
    """Path of one day's tape — folders locally, flat file names on Kaggle."""
    for path in (f'{DATA}/trades/day={day}/{table}.parquet', f'{DATA}/day_{day}_{table}.parquet'):
        if os.path.exists(path): return path

parts = []
for day in sorted(set(train.day) | set(test.day)):          # one day at a time, only the columns needed
    c = pd.read_parquet(tape(day, 'pumpfun_all_swaps'), columns=['mint', 'failed'])
    a = pd.read_parquet(tape(day, 'pumpswap_all_swaps'), columns=['mint'])
    parts.append(pd.DataFrame({'n_curve': c[c.failed == 0].groupby('mint').size(),      # failed = 1 rows are reverted attempts
                               'n_failed': c[c.failed != 0].groupby('mint').size(),
                               'n_pool': a.groupby('mint').size()}))
CNT = pd.concat(parts).fillna(0).rename_axis('mint').reset_index()
def prep(df):
    d = df.merge(cre, on='mint', how='left').merge(CNT, on='mint', how='left')
    d['age_s'] = d.mt - d.created_ts
    return d.sort_values('mt', kind='stable').reset_index(drop=True)      # stable: same-second tokens keep their order

FE = ['n_curve', 'n_failed', 'n_pool', 'age_s', 'dev_balance', 'bundled_buys']
TR, TE = prep(train), prep(test)

LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1, n_jobs=4)

def fit_predict(trn, val):
    y = (trn.max_x.values >= K).astype(int)
    return lgb.LGBMClassifier(**LGB).fit(trn[FE].astype(float), y).predict_proba(val[FE].astype(float))[:, 1]

WIN, EMBARGO, HOLD = 3600, 3600, 5

def buy_threshold(trn, q=1.0):
    """The score level that the top q percent of tokens cleared on the last HOLD training days,
    measured with a model that had not seen those days. It is fixed before the test day is touched."""
    d = sorted(trn.day.unique())
    cal = trn[trn.day >= d[-HOLD]]
    old = trn[(trn.day < d[-HOLD]) & (trn.mt <= cal.mt.min() - WIN - EMBARGO)]
    return float(np.quantile(fit_predict(old, cal), 1 - q / 100))

def decide(p, thr):
    """One token, one decision: tp = K if its own score clears the threshold, otherwise skip.
    Nothing about the other tokens of the day enters — drop any row of test.csv and the rest stay put."""
    return np.where(np.asarray(p) >= thr, K, 0.0)
days = sorted(TR.day.unique())
rows = []
for day in days[-7:]:
    val = TR[TR.day == day].reset_index(drop=True)
    trn = TR[(TR.day < day) & (TR.mt <= val.mt.min() - WIN - EMBARGO)]
    tp = decide(fit_predict(trn, val), buy_threshold(trn))
    s = pnl(tp, val.max_x.values, val.final_x.values)
    rows.append(dict(day=day, tokens=len(val), taken=int((tp > 0).sum()),
                     hits=int((val.max_x.values[tp > 0] >= K).sum()), pnl=round(float(s.sum()), 2)))
WF = pd.DataFrame(rows)
print(WF.to_string(index=False))
print(f'\ntotal {WF.pnl.sum():+.2f} over {len(WF)} days · {int((WF.pnl > 0).sum())} positive days · '
      f'hit rate {100 * WF.hits.sum() / max(WF.taken.sum(), 1):.1f}% (break-even at tp=5 needs ~17%)')
tp = decide(fit_predict(TR, TE), buy_threshold(TR))
sub = pd.DataFrame({'mint': TE.mint, 'tp': tp})
sub.to_csv('submission.csv', index=False)
print(f'submission.csv: {len(sub)} rows, {int((tp > 0).sum())} tokens bought at tp={K:.0f}, the rest 0')
print(sub[sub.tp > 0].head())
```


# retrained_expected_profit

## markdown
# Pump or Dump: two estimators and abstention, version 5

This notebook trains entirely from the currently attached competition data, on CPU, without internet, outside data, embedded predictions, or pretrained weights. All model fits and calibration repeat on each run.

The first estimator combines LightGBM hit classifiers and a CatBoost ordinal classifier with terminal return regressions trained only on missed take-profit outcomes. The second independently predicts the payoff of each action with LightGBM and CatBoost regressors. Earlier out-of-time predictions calibrate both estimators.

`submission.csv` is the primary confidence policy: a target qualifies only when **both** estimators predict profit greater than 0.25. It can abstain from all tokens. `submission_average.csv` is a separately audited challenger: the average predicted profit must exceed 0.15. Both choose among 3x, 4x, 5x, 7x, and 10x, and enter at most 1% of a day's tokens. There is no forced minimum number of trades.

Twenty daily folds exclude two hours before the evaluation day. Five warm up calibration and fifteen report exact competition profit. Each day's calibrators learn only from earlier resolved folds. Hyperparameters and policies were researched on this historical window, so these figures are not an untouched holdout or a promise of future returns.

Features include launch metadata, visible swaps through migration + 60 seconds, net-buying proxies, and earlier resolved creator/wallet histories. Histories release labels only after the past token's resolution window. Raw identities are never model inputs; net buying does not account for unobserved wallet transfers. No current-test outcomes or public scores are consumed by this pipeline.


## code (trimmed)
```
from pathlib import Path
import re
import numpy as np
import pandas as pd
def find_data():
    candidates = [Path('/kaggle/input/competitions/memecoins-pump-or-dump'),
                  Path('/kaggle/input/memecoins-pump-or-dump'), Path('data')]
    candidates += list(Path('/kaggle/input').glob('**/train.csv')) if Path('/kaggle/input').exists() else []
    for p in candidates:
        p = p.parent if p.is_file() else p
        if (p / 'train.csv').exists() and (p / 'test.csv').exists():
            return p
    raise FileNotFoundError('Competition train.csv and test.csv are required')

def metadata_features(data, rows):
    cre = pd.read_csv(data / 'pumpfun_token_creation.csv').drop_duplicates('mint')
    d = rows.merge(cre, on='mint', how='left', validate='one_to_one')
    f = pd.DataFrame(index=d.index)
    numeric = ['pre_total', 'pre_failed', 'entry', 'bundle_size', 'gas_used',
               'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes',
               'bundled_buys', 'bundled_buys_count', 'dev_balance', 'creation_ix_index',
               'pf_program_index', 'direct_pf_invocation', 'mayhem_mode', 'is_cashback_enabled']
    for c in numeric:
        if c in d:
            f[c] = pd.to_numeric(d[c], errors='coerce')
    f['age_s'] = (d.mt - pd.to_numeric(d.created_ts, errors='coerce')).clip(lower=0)
    f['fail_share'] = f.pre_failed / (f.pre_total + f.pre_failed + 1)
    f['fail_per_trade'] = f.pre_failed / (f.pre_total + 1)
    f['trades_per_second'] = f.pre_total / (f.age_s + 60)
    f['dev_share'] = f.dev_balance / 1e9
    f['bundle_share'] = f.bundled_buys / 1e15
    f['average_bundle_buy'] = f.bundled_buys / (f.bundled_buys_count + 1)
    for c in ['pre_total', 'pre_failed', 'entry', 'age_s', 'dev_balance', 'bundled_buys', 'gas_used']:
        f['log_' + c] = np.log1p(f[c].clip(lower=0)) if c != 'entry' else np.log(f[c].clip(lower=1e-15))
    seconds = d.mt % 86400
    f['hour_sin'] = np.sin(seconds * 2 * np.pi / 86400)
    f['hour_cos'] = np.cos(seconds * 2 * np.pi / 86400)
    f['weekday'] = pd.to_datetime(d.mt, unit='s', utc=True).dt.dayofweek
    name, symbol = d['name'].fillna('').astype(str), d.symbol.fillna('').astype(str)
    f['name_length'] = name.str.len()
    f['symbol_length'] = symbol.str.len()
    f['name_upper_share'] = name.map(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    f['name_digit_share'] = name.map(lambda s: sum(c.isdigit() for c in s) / max(len(s), 1))
    f['name_nonascii_share'] = name.map(lambda s: sum(ord(c) > 127 for c in s) / max(len(s), 1))
    f['name_words'] = name.str.split().str.len()
    f['name_symbol_match'] = (name.str.lower() == symbol.str.lower()).astype(int)
    f['token2022'] = (~d.token_program.fillna('').str.startswith('Tokenkeg')).astype(int)
    bs = d.bundle_structure.fillna('').astype(str)
    f['bundle_ops'] = bs.str.split().str.len()
    f['bundle_length'] = bs.str.len()
    for op in ['B', 'S', 'GL', 'GP', 'ATA', 'TR']:
        f['bundle_' + op + '_ops'] = bs.map(lambda s: len(re.findall(r'\d' + op + r'(?=\d|:|\s|$)', s)))
    for op in ['GL', 'GP']:
        f['bundle_' + op + '_max'] = bs.map(lambda s: max([int(x) for x in re.findall(r'\d' + op + r':(\d+)', s)] or [0]))
    if (data / 'pfamm_migrations.csv').exists():
        mig = pd.read_csv(data / 'pfamm_migrations.csv', usecols=['mint', 'mt', 'sol_amount', 'mint_amount', 'pool_migration_fee'])
        mig = mig.drop_duplicates(['mint', 'mt'])
        m = rows[['mint', 'mt']].merge(mig, how='left', on=['mint', 'mt'], validate='one_to_one')
        f['migration_sol'] = m.sol_amount / 1e9
        f['migration_tokens'] = m.mint_amount / 1e6
        f['migration_price'] = f.migration_sol / f.migration_tokens.clip(lower=1)
        f['entry_vs_migration'] = f.entry / f.migration_price.clip(lower=1e-15)
        f['migration_fee'] = m.pool_migration_fee / 1e9
    return f.replace([np.inf, -np.inf], np.nan).astype('float32')
"""Per-token features from only trades at or before migration + 60 seconds."""
from pathlib import Path
import gc
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WSOL = 'So11111111111111111111111111111111111111112'
AMM_COLUMNS = ['mint', 'ts_rel', 'tx_idx', 'slot', 'direction', 'sol', 'tok',
               'signing_wallet', 'fee_payer', 'base_token', 'new_price',
               'pool_base_token_reserves_after', 'pool_quote_token_reserves_after',
               'fee', 'provided_gas_fee', 'consumed_gas', 'virtual_quote_reserves',
               'can_boost', 'buy_back_fees_basis_points', 'cash_back_fees_basis_points']
CURVE_COLUMNS = ['mint', 'ts_rel', 'tx_idx', 'ix_idx', 'direction', 'sol', 'tok',
                 'wallet', 'failed', 'new_price', 'fee', 'consumed_gas']


def safe_div(a, b):
    return a / b.replace(0, np.nan)


def concentration(d, f, prefix):
    w = d.groupby(['mint','wallet'], sort=False).sol.sum()
    total = w.groupby('mint').sum()
    f[prefix+'top_wallet_share'] = safe_div(w.groupby('mint').max(),total)
    shares = w / w.groupby('mint').transform('sum').replace(0,np.nan)
    f[prefix+'hhi'] = (shares ** 2).groupby('mint').sum()
    return f


def amm_features(a):
    a = a[(a.ts_rel >= 0)&(a.ts_rel <= 60)].copy()
    a = a.rename(columns={'signing_wallet':'wallet'})
    raw_buy = a.direction.astype(str).str.upper().str.startswith('B')
    base_sol = a.base_token.astype(str).str.rstrip('\x00').str.replace(r'\\0','',regex=True).eq(WSOL)
    a['buy'] = np.where(base_sol, ~raw_buy, raw_buy).astype(int)
    a['buy_sol'] = a.sol * a.buy
    a['signed_sol'] = a.sol * (2*a.buy-1)
    br = a.pool_base_token_reserves_after.astype(float)
    qr = a.pool_quote_token_reserves_after.astype(float)
    a['price'] = np.where(base_sol, br / qr.clip(lower=1) / 1000,
                         qr / br.clip(lower=1) / 1000)
    a['depth'] = np.where(base_sol,br,qr) / 1e9
    a = a.sort_values(['mint','ts_rel','tx_idx'],kind='stable')
    g=a.groupby('mint',sort=False)
    f=pd.DataFrame(index=g.size().index)
    f['amm_n']=g.size(); f['amm_volume']=g.sol.sum();f['amm_wallets']=g.wallet.nunique()
    f['amm_buy_share']=safe_div(g.buy_sol.sum(),f.amm_volume)
    f['amm_mean_size']=g.sol.mean();f['amm_max_size']=g.sol.max();f['amm_median_size']=g.sol.median()
    f['amm_trades_per_wallet']=safe_div(f.amm_n,f.amm_wallets)
    f['amm_slots']=g.slot.nunique();f['amm_trades_per_slot']=safe_div(f.amm_n,f.amm_slots)
    f=concentration(a,f,'amm_')
    for low,high,label in [(0,15,'early'),(15,30,'middle'),(30,61,'late'),(45,61,'tail')]:
        z=a[(a.ts_rel>=low)&(a.ts_rel<high)]; gg=z.groupby('mint',sort=False)
        f[label+'_n']=gg.size().reindex(f.index).fillna(0)
        f[label+'_volume']=gg.sol.sum().reindex(f.index).fillna(0)
        f[label+'_wallets']=gg.wallet.nunique().reindex(f.index).fillna(0)
        f[label+'_buy_share']=safe_div(gg.buy_sol.sum(),f[label+'_volume'])
        f[label+'_net_volume']=gg.signed_sol.sum().reindex(f.index).fillna(0)
        f[label+'_return']=safe_div(gg.price.last(),gg.price.first())
    f['late_over_early_volume']=safe_div(f.late_volume,f.early_volume)
    f['late_over_early_wallets']=safe_div(f.late_wallets,f.early_wallets)
    f['price_first']=g.price.first();f['price_last']=g.price.last()
    f['return_60']=safe_div(f.price_last,f.price_first)
    f['at_high']=safe_div(f.price_last,g.price.max())
    f['runup']=safe_div(g.price.max(),f.price_first)
    f['price_range']=safe_div(g.price.max(),g.price.min())
    f['price_std']=safe_div(g.price.std(),g.price.mean())
    f['depth_first']=g.depth.first();f['depth_last']=g.depth.last()
    f['depth_growth']=safe_div(f.depth_last,f.depth_first)
    f['volume_over_depth']=safe_div(f.amm_volume,f.depth_first)
    f['depth_at_peak']=safe_div(f.depth_last,g.depth.max())
    a['funded']=(a.wallet!=a.fee_payer).astype(float)
    f['funded_share']=g.funded.mean()
    buys=a[a.buy==1]; sells=a[a.buy==0]
    f['buy_wallets']=buys.groupby('mint').wallet.nunique()
    f['sell_wallets']=sells.groupby('mint').wallet.nunique()
    f['largest_buy']=buys.groupby('mint').sol.max()
    f['largest_sell']=sells.groupby('mint').sol.max()
    bset=buys.groupby('mint').wallet.agg(set);sset=sells.groupby('mint').wallet.agg(set)
    f['roundtrip_share']=pd.Series({m:len(b & sset.get(m,set()))/max(len(b),1) for m,b in bset.items()})
    ew=a[a.ts_rel<15].groupby('mint').wallet.agg(set)
    lw=a[a.ts_rel>=30].groupby('mint').wallet.agg(set)
    f['fresh_late_wallets']=pd.Series({m:len(w-ew.get(m,set())) for m,w in lw.items()})
    for c in ['fee','provided_gas_fee','consumed_gas','virtual_quote_reserves',
              'can_boost','buy_back_fees_basis_points','cash_back_fees_basis_points']:
        if c in a:
            f['amm_'+c+'_mean']=g[c].mean()
    return f


def curve_features(c):
    c=c[c.ts_rel<=60].copy()
    ok=c[c.failed==0].copy()
    ok=ok.sort_values(['mint','ts_rel','tx_idx','ix_idx'],kind='stable')
    ok['buy'] = ok.direction.str.lower().eq('buy').astype(int)
    ok['buy_sol']=ok.sol*ok.buy
    g=ok.groupby('mint',sort=False)
    f=pd.DataFrame(index=g.size().index)
    f['curve_n']=g.size();f['curve_volume']=g.sol.sum();f['curve_wallets']=g.wallet.nunique()
    f['curve_duration']=-g.ts_rel.min()
    f['curve_buy_share']=safe_div(g.buy_sol.sum(),f.curve_volume)
    f['curve_max_size']=g.sol.max()
    f['curve_failed']=c[c.failed!=0].groupby('mint').size().reindex(f.index).fillna(0)
    f['curve_fail_share']=safe_div(f.curve_failed,f.curve_failed+f.curve_n)
    f['curve_last_price']=g.new_price.last()/1000
    f=concentration(ok,f,'curve_')
    for seconds in [60,300,600]:
        z=ok[ok.ts_rel>=-seconds];gg=z.groupby('mint')
        f[f'curve_last{seconds}_volume_share']=safe_div(gg.sol.sum(),f.curve_volume)
        f[f'curve_last{seconds}_trade_share']=safe_div(gg.size(),f.curve_n)
        f[f'curve_last{seconds}_buy_share']=safe_div(gg.buy_sol.sum(),gg.sol.sum())
    return f


def position_features(c,a):
    """Net token buying from visible swaps; no claims about unobserved transfers."""
    c=c[(c.failed==0)&(c.ts_rel<=60)].copy()
    c['signed_tok']=np.where(c.direction.str.lower().eq('buy'),c.tok,-c.tok)
    c['buy_tok']=np.where(c.direction.str.lower().eq('buy'),c.tok,0.)
    c['sell_tok']=np.where(c.direction.str.lower().eq('buy'),0.,c.tok)
    a=a[a.ts_rel.between(0,60)].copy().rename(columns={'signing_wallet':'wallet'})
    rb=a.direction.astype(str).str.upper().str.startswith('B')
    bs=a.base_token.astype(str).str.rstrip('\x00').str.replace(r'\\0','',regex=True).eq(WSOL)
    buy=np.where(bs,~rb,rb)
    a['signed_tok']=np.where(buy,a.tok,-a.tok)
    a['buy_tok']=np.where(buy,a.tok,0.);a['sell_tok']=np.where(buy,0.,a.tok)
    cw=c.groupby(['mint','wallet'],sort=False).signed_tok.sum()
    aw=a.groupby(['mint','wallet'],sort=False).signed_tok.sum()
    w=pd.concat([cw.rename('curve'),aw.rename('amm')],axis=1).fillna(0)
    w['net']=(w.curve+w.amm).clip(lower=0)
    w['old_position']=w.curve.clip(lower=0)
    w['exited_old_tokens']=np.minimum(w.old_position,(-w.amm).clip(lower=0))
    w['old_seller']=((w.old_position>0)&(w.amm<0)).astype(float)
    w['fresh_positive']=((w.old_position==0)&(w.amm>0)).astype(float)
    g=w.groupby('mint',sort=False);f=pd.DataFrame(index=g.size().index)
    f['visible_net_tokens']=g.net.sum()
    f['visible_position_wallets']=(w.net>0).groupby('mint').sum()
    f['visible_top_position_share']=safe_div(g.net.max(),f.visible_net_tokens)
    shares=safe_div(w.net,w.net.groupby('mint').transform('sum'))
    f['visible_position_hhi']=(shares**2).groupby('mint').sum()
    f['old_position_exit_share']=safe_div(g.exited_old_tokens.sum(),g.old_position.sum())
    f['old_position_seller_wallets']=g.old_seller.sum()
    f['fresh_position_wallets']=g.fresh_positive.sum()
    f['fresh_position_token_share']=safe_div(w.net.where(w.fresh_positive>0,0).groupby('mint').sum(),f.visible_net_tokens)
    # Separate volume turnover from retained positions.
    ag=a.groupby('mint',sort=False)
    f['amm_token_buy_share']=safe_div(ag.buy_tok.sum(),ag.tok.sum())
    f['amm_net_token_flow']=ag.signed_tok.sum()/1e9
    f['token_turnover_vs_visible_position']=safe_div(ag.tok.sum(),f.visible_net_tokens)
    cg=c.groupby('mint',sort=False)
    f['curve_token_buy_share']=safe_div(cg.buy_tok.sum(),cg.tok.sum())
    f['curve_token_turnover_vs_position']=safe_div(cg.tok.sum(),g.old_position.sum())
    # First half vs second half of the minute, in token rather than SOL units.
    for label,mask in [('early',a.ts_rel<15),('late',a.ts_rel>=30)]:
        z=a[mask];gg=z.groupby('mint')
        f[label+'_token_net_flow']=gg.signed_tok.sum()/1e9
        f[label+'_token_buy_share']=safe_div(gg.buy_tok.sum(),gg.tok.sum())
    return f


def read_columns(path, columns):
    available=pq.read_schema(path).names
    return pd.read_parquet(path,columns=[c for c in columns if c in available])


def build_tape(data, rows, return_edges=False):
    start=time.time();frames=[];edges=[]
    required=set(rows.day)
    for i,day in enumerate(sorted(required),1):
        flat=data/f'day_{day}_pumpswap_all_swaps.parquet'
        ap=flat if flat.exists() else data/'trades'/f'day={day}'/'pumpswap_all_swaps.parquet'
        cp=data/f'day_{day}_pumpfun_all_swaps.parquet'
        if not cp.exists():cp=data/'trades'/f'day={day}'/'pumpfun_all_swaps.parquet'
        if not ap.exists():raise FileNotFoundError(f'Missing trade partition for {day}')
        a=read_columns(ap,AMM_COLUMNS)
        mints=set(rows.loc[rows.day==day,'mint'])
        a=a[a.mint.isin(mints)]
        if return_edges:
            raw=a.direction.astype(str).str.upper().str.startswith('B')
            bs=a.base_token.astype(str).str.rstrip('\x00').str.replace(r'\\0','',regex=True).eq(WSOL)
            buy=np.where(bs,~raw,raw)&a.ts_rel.between(0,60)
            e=a.loc[buy,['mint','signing_wallet','sol','ts_rel']].rename(columns={'signing_wallet':'wallet'})
            edges.append(e.groupby(['mint','wallet'],as_index=False,sort=False).agg(sol=('sol','sum'),first=('ts_rel','min')))
        f=amm_features(a)
        if cp.exists():
            c=read_columns(cp,CURVE_COLUMNS);c=c[c.mint.isin(mints)]
            f=f.join(curve_features(c),how='outer')
            f=f.join(position_features(c,a),how='outer')
            del c;gc.collect()
        del a;gc.collect()
        f['migration_pop']=safe_div(f.price_first,f.curve_last_price) if 'curve_last_price' in f else np.nan
        f=f.drop(columns=['price_first','price_last','curve_last_price'],errors='ignore')
        frames.append(f.reset_index())
        print(f'Tape {i}/{len(required)}: {day}, {len(f)} tokens, {time.time()-start:.0f}s',flush=True)
    tape=pd.concat(frames,ignore_index=True)
    assert not tape.mint.duplicated().any()
    features=rows[['mint']].merge(tape,on='mint',how='left',validate='one_to_one').drop(columns='mint')
    features=features.replace([np.inf,-np.inf],np.nan).astype('float32')
    return (features,pd.concat(edges,ignore_index=True)) if return_edges else features

"""Wallet/creator statistics use only outcomes resolved before the decision."""
import numpy as np
import pandas as pd


def resolved_history(rows, edges, creators):
    # IDs are only indexes into cumulative counters, never model features.
    wallets=edges.wallet.unique()
    wmap={w:i for i,w in enumerate(wallets)}
    edges=edges.copy();edges['wid']=edges.wallet.map(wmap).astype('int32')
    by_mint={m:(g.wid.to_numpy(),g.sol.to_numpy(),g['first'].to_numpy())
             for m,g in edges.groupby('mint',sort=False)}
    creator_by_mint=creators.drop_duplicates('mint').set_index('mint').creator.to_dict()
    cmap={c:i for i,c in enumerate(creators.creator.unique())}
    nc,nw=len(cmap),len(wmap)
    # count, reach3, reach5, reach7, reach10, log maximum, final surplus
    ws=np.zeros((nw,7));cs=np.zeros((nc,7));global_sum=np.zeros(7)
    ordered=rows.sort_values('mt').reset_index().rename(columns={'index':'original'})
    ordered['max_x']=pd.to_numeric(ordered.get('max_x',np.nan),errors='coerce')
    ordered['finalx']=pd.to_numeric(ordered.get('finalx',np.nan),errors='coerce')
    mints=ordered.mint.to_numpy();mts=ordered.mt.to_numpy();mx=ordered.max_x.to_numpy();fx=ordered.finalx.to_numpy()
    features=[];j=0
    for i,mint in enumerate(mints):
        # Previous token's snapshot at mt+60 resolves at mt+3660.
        # Current decision at mt+60: previous migration must be <= current mt-3600.
        while j<i and mts[j]+3660<=mts[i]+60:
            if np.isfinite(mx[j]) and np.isfinite(fx[j]):
                v=np.array([1,mx[j]>=3,mx[j]>=5,mx[j]>=7,mx[j]>=10,np.log1p(min(mx[j],100)),min(max(fx[j]-.3,0),5)],dtype=float)
                global_sum+=v
                cid=cmap.get(creator_by_mint.get(mints[j]))
                if cid is not None:cs[cid]+=v
                e=by_mint.get(mints[j])
                if e is not None:ws[e[0]]+=v
            j+=1
        base=global_sum[1:]/max(global_sum[0],1)
        f={}
        cid=cmap.get(creator_by_mint.get(mint))
        c=cs[cid] if cid is not None else np.zeros(7)
        f['creator_resolved_count']=c[0]
        for k,name in enumerate(['reach3','reach5','reach7','reach10','logmax','surplus'],1):
            f['creator_'+name]=(c[k]+5*base[k-1])/(c[0]+5)
        e=by_mint.get(mint)
        if e is not None and len(e[0]):
            s=ws[e[0]];n=s[:,0];weights=np.sqrt(np.maximum(e[1],0))
            weights=weights/max(weights.sum(),1e-10)
            known=n>=3
            f['wallet_prior_count_mean']=float(np.mean(n))
            f['wallet_prior_count_max']=float(np.max(n))
            f['wallet_known_share']=float(np.mean(known))
            f['wallet_known_volume_share']=float(np.sum(weights[known]))
            f['wallet_known_n']=int(known.sum())
            for k,name in enumerate(['reach3','reach5','reach7','reach10','logmax','surplus'],1):
                rate=(s[:,k]+10*base[k-1])/(n+10)
                f['wallet_'+name+'_mean']=float(np.mean(rate))
                f['wallet_'+name+'_weighted']=float(np.dot(rate,weights))
                f['wallet_'+name+'_top3']=float(np.mean(np.sort(rate)[-3:]))
                f['wallet_'+name+'_max']=float(np.max(rate))
                early=e[2]<15
                heavy=e[1]>=np.quantile(e[1],.75)
                f['early_wallet_'+name+'_weighted']=float(np.dot(rate[early],weights[early])/max(weights[early].sum(),1e-10)) if early.any() else base[k-1]
                f['large_wallet_'+name+'_weighted']=float(np.dot(rate[heavy],weights[heavy])/max(weights[heavy].sum(),1e-10)) if heavy.any() else base[k-1]
            f['wallet_elite_share']=float(np.sum(weights[(n>=5)&(s[:,2]>=2)]))
        f['original']=int(ordered.original.iloc[i]);features.append(f)
    return pd.DataFrame(features).set_index('original').reindex(range(len(rows))).fillna(0).astype('float32')

"""Correct conditional payoffs and calibration from earlier out-of-time predictions."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.special import expit,logit
from scipy.optimize import minimize

TRADE_LEVELS=np.array([3.,4.,5.,7.,10.])


def recency_weights(rows,idx,half_life=14):
    mt=rows.mt.to_numpy()[idx]
    return np.exp2((mt-mt.max())/(86400*half_life))


def fit_components(x,rows,ti,vi,family,fit_holding=True):
    features=x.to_numpy(dtype='float32')
    mx=rows.max_x.to_numpy()[ti]
    weight=recency_weights(rows,ti)
    p=np.zeros((len(vi),len(TRADE_LEVELS)))
    h=np.zeros_like(p)
    params=dict(n_estimators=350,learning_rate=.025,num_leaves=15,
                min_child_samples=150,reg_lambda=20.,reg_alpha=1.,
                colsample_bytree=.8,subsample=.8,subsample_freq=1,
                verbosity=-1,n_jobs=4)
    if family=='cat':
        # One ordinal distribution shares statistical strength across take-profit levels.
        y=np.searchsorted(TRADE_LEVELS,mx,side='right')
        model=CatBoostClassifier(iterations=600,depth=4,learning_rate=.04,
            l2_leaf_reg=15,loss_function='MultiClass',random_seed=37,
            thread_count=4,verbose=False,allow_writing_files=False)
        xx=np.nan_to_num(features,nan=-999.,posinf=-999.,neginf=-999.)
        model.fit(xx[ti],y,sample_weight=weight)
        probs=model.predict_proba(xx[vi]);classes=model.classes_
        for j in range(len(TRADE_LEVELS)):
            p[:,j]=probs[:,classes>j].sum(axis=1)
    else:
        for j,level in enumerate(TRADE_LEVELS):
            model=lgb.LGBMClassifier(**params,random_state=37)
            model.fit(features[ti],(mx>=level).astype(int),sample_weight=weight)
            p[:,j]=model.predict_proba(features[vi])[:,1]
    if not fit_holding:
        return np.minimum.accumulate(p,axis=1),h
    held=np.maximum(rows.finalx.to_numpy()[ti]-1.3,-1).clip(-1,5)
    for j,level in enumerate(TRADE_LEVELS):
        miss=mx<level
        # Winners are excluded: E[held | miss], not E[held] across all outcomes.
        target=held[miss]
        miss_mean=np.average(target,weights=weight[miss])
        hp=dict(params);hp.update(n_estimators=180,num_leaves=7,min_child_samples=200,reg_lambda=30.)
        model=lgb.LGBMRegressor(**hp,random_state=53)
        model.fit(features[ti[miss]],target,sample_weight=weight[miss])
        conditional=.5*model.predict(features[vi])+.5*miss_mean
        # Do not buy based on a predicted positive terminal return alone.
        h[:,j]=conditional.clip(-1,-.5)
    # Ensure the survival curve is decreasing in target.
    p=np.minimum.accumulate(p,axis=1)
    return p,h


def calibration_parameters(p,mx,weights=None):
    """Regularized Platt calibration; only earlier daily OOF records may be passed."""
    z=logit(np.clip(p,1e-5,1-1e-5))
    y=(np.asarray(mx)[:,None]>=TRADE_LEVELS).astype(float)
    w=np.ones(len(p)) if weights is None else np.asarray(weights)
    w=w/w.mean()
    def obj(v):
        # Shared slope and softly shrunk per-level intercepts reduce tail overfitting.
        logits=v[0]*z+v[1:]
        loss=(np.logaddexp(0,logits)-y*logits)*w[:,None]
        penalty=40*(v[0]-1)**2+20*np.sum(v[1:]**2)
        gradlog=(expit(logits)-y)*w[:,None]
        grad=np.r_[np.sum(gradlog*z)+80*(v[0]-1),gradlog.sum(axis=0)+40*v[1:]]
        return float(loss.sum()+penalty),grad
    opt=minimize(obj,np.r_[1.,np.zeros(len(TRADE_LEVELS))],jac=True,method='L-BFGS-B',
                 bounds=[(.5,2.)]+[(-2.5,2.5)]*len(TRADE_LEVELS))
    return opt.x


def calibrated_profit(p,h,parameters=None):
    if parameters is not None:
        p=expit(parameters[0]*logit(np.clip(p,1e-5,1-1e-5))+parameters[1:])
    p=np.minimum.accumulate(p,axis=1)
    return p*(TRADE_LEVELS-1.3)+(1-p)*h,p


def profit_policy(scores,margin=.15,max_fraction=None):
    best=scores.argmax(axis=1)
    tp=TRADE_LEVELS[best].copy()
    tp[scores[np.arange(len(scores)),best]<=margin]=0.
    if max_fraction is not None:
        budget=max(1,int(len(tp)*max_fraction))
        keep=np.argsort(-scores.max(axis=1),kind='stable')[:budget]
        capped=np.zeros_like(tp);capped[keep]=tp[keep];tp=capped
    return tp


def actual_profit(tp,mx,fx):
    return np.where(tp==0,0,np.where(mx>=tp,tp-1.3,np.maximum(fx-1.3,-1)))


def evaluate(features_path,rows_path,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    x=pd.read_parquet(features_path);rows=pd.read_csv(rows_path)
    train=rows[rows.max_x.notna()];days=sorted(train.day.unique())
    # First ten days are training warmup. Five OOF days warm up the calibrator.
    validation_days=days[10:];warmup_days=validation_days[:5]
    probs={f:np.full((len(rows),5),np.nan) for f in ['lgb','cat']}
    holds={f:np.full((len(rows),5),np.nan) for f in ['lgb','cat']}
    reports=[];start=time.time()
    for day in validation_days:
        boundary=pd.Timestamp(day,tz='UTC').timestamp()-7200
        ti=np.flatnonzero((rows.mt.to_numpy()<=boundary)&rows.max_x.notna().to_numpy())
        vi=np.flatnonzero((rows.day.to_numpy()==day)&rows.max_x.notna().to_numpy())
        for family in ['lgb','cat']:
            probs[family][vi],holds[family][vi]=fit_components(x,rows,ti,vi,family)
        for family in ['lgb','cat','ensemble']:
            p=probs[family][vi] if family!='ensemble' else .5*(probs['lgb'][vi]+probs['cat'][vi])
            h=holds['lgb'][vi]
            previous=(rows.mt.to_numpy()<=boundary)&np.isfinite(probs['lgb'][:,0])&np.isfinite(probs['cat'][:,0])
            cp=probs[family][previous] if family!='ensemble' else .5*(probs['lgb'][previous]+probs['cat'][previous])
            pars=calibration_parameters(cp,rows.max_x[previous],recency_weights(rows,np.flatnonzero(previous),10)) if previous.sum()>=1500 else None
            scores,calp=calibrated_profit(p,h,pars)
            tp=profit_policy(scores)
            realized=actual_profit(tp,rows.max_x.to_numpy()[vi],rows.finalx.to_numpy()[vi])
            r=dict(day=day,family=family,taken=int((tp>0).sum()),hits=int(((tp>0)&(rows.max_x.to_numpy()[vi]>=tp)).sum()),
                   pnl=float(realized.sum()),expected_pnl=float(np.where(tp>0,scores.max(axis=1),0).sum()),
                   warmup=day in warmup_days)
            reports.append(r)
        print(day,' | '.join(f"{r['family']}: {r['pnl']:+.2f} ({r['taken']} positions)" for r in reports[-3:]),f'{time.time()-start:.0f}s',flush=True)
        pd.DataFrame(reports).to_csv(outdir/'daily_results.csv',index=False)
        for family in ['lgb','cat']:
            np.save(outdir/(family+'_probabilities.npy'),probs[family])
            np.save(outdir/(family+'_holds.npy'),holds[family])
    report=pd.DataFrame(reports)
    print('Summary after calibration warmup:',flush=True)
    for f,g in report[~report.warmup].groupby('family'):
        print(f,'PnL',round(g.pnl.sum(),3),'days+',int((g.pnl>0).sum()),'worst',round(g.pnl.min(),3),'taken',int(g.taken.sum()),flush=True)
    return report


def final_prediction(x,rows,lp,cp,holds,outdir):
    """Final model and calibrator are learned from this attached window, every run."""
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    ti=np.flatnonzero(rows.max_x.notna().to_numpy())
    vi=np.flatnonzero(rows.max_x.isna().to_numpy())
    start=pd.Timestamp(rows.day.iloc[vi[0]],tz='UTC').timestamp()
    assert (rows.mt.to_numpy()[ti]<=start-7200).all(),'Training labels cross the test embargo'
    previous=(rows.mt.to_numpy()<=start-7200)&np.isfinite(lp[:,0])&np.isfinite(cp[:,0])
    ensemble=.5*(lp+cp)
    pars=calibration_parameters(ensemble[previous],rows.max_x[previous],recency_weights(rows,np.flatnonzero(previous),10))
    p1,h=fit_components(x,rows,ti,vi,'lgb')
    p2,_=fit_components(x,rows,ti,vi,'cat')
    scores,p=calibrated_profit(.5*(p1+p2),h,pars)
    tp=profit_policy(scores,margin=.15,max_fraction=.01)
    sub=pd.DataFrame({'mint':rows.mint.iloc[vi].to_numpy(),'tp':tp})
    assert not sub.mint.duplicated().any()
    assert ((sub.tp==0)|sub.tp.between(3,100)).all()
    sub.to_csv(outdir/'submission.csv',index=False)
    diag=rows.iloc[vi][['mint','mt','entry']].reset_index(drop=True).copy()
    for j,level in enumerate(TRADE_LEVELS):
        diag[f'p_{level:g}']=p[:,j];diag[f'miss_return_{level:g}']=h[:,j];diag[f'ev_{level:g}']=scores[:,j]
    diag['tp']=tp;diag.to_csv(outdir/'prediction_diagnostics.csv',index=False)
    summary={'test_day':str(rows.day.iloc[vi[0]]),'train_rows':len(ti),'test_rows':len(vi),
             'positions':int((tp>0).sum()),'levels':{str(k):int(v) for k,v in sub.tp.value_counts().items()},
             'calibration_parameters':pars.tolist(),'entry_margin':.15,'daily_exposure_fraction':.01,
             'expected_selected_profit':float(np.where(tp>0,scores.max(axis=1),0).sum())}
    (outdir/'prediction_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    return sub



"""An alternative critic learns the scored return of each action directly."""
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize



def action_rewards(rows,idx):
    mx=rows.max_x.to_numpy()[idx,None];fx=rows.finalx.to_numpy()[idx,None]
    rewards=np.where(mx>=TRADE_LEVELS,TRADE_LEVELS-1.3,np.maximum(fx-1.3,-1))
    # Ignore windfall terminal marks above the planned exit when learning value.
    # Evaluation still uses the exact, unmodified competition metric.
    return np.minimum(rewards,TRADE_LEVELS-1.3)


def fit_values(x,rows,ti,vi):
    xx=x.to_numpy(dtype='float32');y=action_rewards(rows,ti);weight=recency_weights(rows,ti)
    p1=np.zeros((len(vi),5))
    for j in range(5):
        model=lgb.LGBMRegressor(n_estimators=350,learning_rate=.025,num_leaves=15,
             min_child_samples=150,reg_lambda=20,reg_alpha=1,colsample_bytree=.8,
             subsample=.8,subsample_freq=1,verbosity=-1,n_jobs=4,random_state=71)
        model.fit(xx[ti],y[:,j],sample_weight=weight);p1[:,j]=model.predict(xx[vi])
    model=CatBoostRegressor(iterations=600,depth=4,learning_rate=.04,l2_leaf_reg=15,
        loss_function='MultiRMSE',random_seed=71,thread_count=4,verbose=False,allow_writing_files=False)
    xx=np.nan_to_num(xx,nan=-999.,posinf=-999.,neginf=-999.)
    model.fit(xx[ti],y,sample_weight=weight);p2=model.predict(xx[vi])
    return .5*(p1+p2)


def value_calibration(pred,rewards,weights):
    # A shared, shrunk slope and per-action offsets use only past OOF rewards.
    w=weights/weights.mean()
    def obj(v):
        error=v[0]*pred+v[1:]-rewards
        # The score is a mean reward. Squared loss preserves the contribution of
        # rare winners; the training rewards are already bounded per action.
        grad_error=error*w[:,None]
        loss=.5*error**2*w[:,None]
        val=loss.sum()+30*(v[0]-1)**2+30*(v[1:]**2).sum()
        grad=np.r_[(grad_error*pred).sum()+60*(v[0]-1),grad_error.sum(axis=0)+60*v[1:]]
        return val,grad
    fit=minimize(obj,np.r_[1.,np.zeros(5)],jac=True,method='L-BFGS-B',bounds=[(.25,1.5)]+[(-1,1)]*5)
    return fit.x


def run_value(features,rows_path,out):
    import time,json
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    x=pd.read_parquet(features);rows=pd.read_csv(rows_path);days=sorted(rows.loc[rows.max_x.notna(),'day'].unique())
    oof=np.full((len(rows),5),np.nan);records=[];start=time.time()
    for day in days[10:]:
        boundary=pd.Timestamp(day,tz='UTC').timestamp()-7200
        ti=np.flatnonzero((rows.mt.to_numpy()<=boundary)&rows.max_x.notna().to_numpy())
        vi=np.flatnonzero((rows.day.to_numpy()==day)&rows.max_x.notna().to_numpy())
        oof[vi]=fit_values(x,rows,ti,vi)
        previous=(rows.mt.to_numpy()<=boundary)&np.isfinite(oof[:,0])
        pars=value_calibration(oof[previous],action_rewards(rows,np.flatnonzero(previous)),recency_weights(rows,np.flatnonzero(previous),10)) if previous.sum()>=1500 else np.r_[1.,np.zeros(5)]
        scores=pars[0]*oof[vi]+pars[1:]
        tp=profit_policy(scores,.15,.01);pn=actual_profit(tp,rows.max_x.to_numpy()[vi],rows.finalx.to_numpy()[vi])
        records.append(dict(day=day,taken=int((tp>0).sum()),hits=int(((tp>0)&(rows.max_x.to_numpy()[vi]>=tp)).sum()),pnl=float(pn.sum()),warmup=day in days[10:15]))
        pd.DataFrame(records).to_csv(out/'daily_results.csv',index=False);np.save(out/'oof_values.npy',oof)
        print(day,'PnL',round(pn.sum(),3),'positions',int((tp>0).sum()),'seconds',round(time.time()-start),flush=True)
    report=pd.DataFrame(records);v=report[~report.warmup];print('TOTAL',v.pnl.sum(),'positive',(v.pnl>0).sum(),'worst',v.pnl.min(),flush=True)
    return report



"""Compare independent hit/miss and direct-payoff estimators chronologically."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd


def combined_scores(rows, probabilities, holds, values, previous, vi):
    past=np.flatnonzero(previous)
    weights=recency_weights(rows,past,10) if len(past) else None
    hitpars=calibration_parameters(probabilities[previous],rows.max_x.to_numpy()[previous],weights) if len(past)>=1500 else None
    valuepars=value_calibration(values[previous],action_rewards(rows,past),weights) if len(past)>=1500 else np.r_[1.,np.zeros(5)]
    hit_ev,_=calibrated_profit(probabilities[vi],holds[vi],hitpars)
    value_ev=valuepars[0]*values[vi]+valuepars[1:]
    return hit_ev,value_ev,hitpars,valuepars


def score_policies(rows,probabilities,holds,values,outdir):
    """Each day's calibration uses only predictions from earlier resolved days."""
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    days=sorted(rows.loc[rows.max_x.notna(),'day'].unique())
    records=[]
    for day in days[10:]:
        boundary=pd.Timestamp(day,tz='UTC').timestamp()-7200
        previous=(rows.mt.to_numpy()<=boundary)&np.isfinite(probabilities[:,0])&np.isfinite(values[:,0])
        vi=np.flatnonzero((rows.day.to_numpy()==day)&rows.max_x.notna().to_numpy())
        hit_ev,value_ev,_,_=combined_scores(rows,probabilities,holds,values,previous,vi)
        for name,scores,margin in [('confidence',np.minimum(hit_ev,value_ev),.25),('average',.5*(hit_ev+value_ev),.15)]:
            tp=profit_policy(scores,margin,.01)
            pnl=actual_profit(tp,rows.max_x.to_numpy()[vi],rows.finalx.to_numpy()[vi])
            records.append(dict(day=day,policy=name,taken=int((tp>0).sum()),hits=int(((tp>0)&(rows.max_x.to_numpy()[vi]>=tp)).sum()),pnl=float(pnl.sum()),warmup=day in days[10:15]))
    report=pd.DataFrame(records);report.to_csv(outdir/'daily_results.csv',index=False)
    summary={}
    for name,g in report[~report.warmup].groupby('policy'):
        summary[name]=dict(total_profit=float(g.pnl.sum()),positive_days=int((g.pnl>0).sum()),scored_days=len(g),worst_day=float(g.pnl.min()),positions=int(g.taken.sum()))
    (outdir/'validation_summary.json').write_text(json.dumps(summary,indent=2))
    print('Chronological validation:',json.dumps(summary),flush=True)
    return report


def fit_oof(x,rows,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    days=sorted(rows.loc[rows.max_x.notna(),'day'].unique())
    p=np.full((len(rows),5),np.nan);h=p.copy();values=p.copy();start=time.time()
    for day in days[10:]:
        boundary=pd.Timestamp(day,tz='UTC').timestamp()-7200
        ti=np.flatnonzero((rows.mt.to_numpy()<=boundary)&rows.max_x.notna().to_numpy())
        vi=np.flatnonzero((rows.day.to_numpy()==day)&rows.max_x.notna().to_numpy())
        lp,h[vi]=fit_components(x,rows,ti,vi,'lgb')
        cp,_=fit_components(x,rows,ti,vi,'cat',fit_holding=False)
        p[vi]=.5*(lp+cp)
        values[vi]=fit_values(x,rows,ti,vi)
        print('OOF',day,'elapsed seconds',round(time.time()-start),flush=True)
        for name,a in [('probabilities',p),('holds',h),('values',values)]:
            np.save(outdir/(name+'.npy'),a)
    return p,h,values


def final_consensus(x,rows,p,h,values,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    ti=np.flatnonzero(rows.max_x.notna().to_numpy());vi=np.flatnonzero(rows.max_x.isna().to_numpy())
    boundary=pd.Timestamp(rows.day.iloc[vi[0]],tz='UTC').timestamp()-7200
    assert (rows.mt.to_numpy()[ti]<=boundary).all(),'Training labels cross test embargo'
    previous=(rows.mt.to_numpy()<=boundary)&np.isfinite(p[:,0])&np.isfinite(values[:,0])
    p=p.copy();h=h.copy();values=values.copy()
    lp,h[vi]=fit_components(x,rows,ti,vi,'lgb')
    cp,_=fit_components(x,rows,ti,vi,'cat',fit_holding=False)
    p[vi]=.5*(lp+cp);values[vi]=fit_values(x,rows,ti,vi)
    hit_ev,value_ev,hitpars,valuepars=combined_scores(rows,p,h,values,previous,vi)
    consensus=np.minimum(hit_ev,value_ev);average=.5*(hit_ev+value_ev)
    diag=pd.DataFrame({'mint':rows.mint.iloc[vi].to_numpy()})
    for j,level in enumerate(TRADE_LEVELS):
        diag[f'hit_ev_{level:g}']=hit_ev[:,j];diag[f'direct_ev_{level:g}']=value_ev[:,j]
        diag[f'consensus_ev_{level:g}']=consensus[:,j]
    summary=dict(test_day=str(rows.day.iloc[vi[0]]),train_rows=len(ti),test_rows=len(vi),hit_calibration=hitpars.tolist(),value_calibration=valuepars.tolist(),daily_exposure_fraction=.01,policies={})
    for name,scores,margin,filename in [('confidence',consensus,.25,'submission.csv'),('average',average,.15,'submission_average.csv')]:
        tp=profit_policy(scores,margin,.01)
        sub=pd.DataFrame({'mint':rows.mint.iloc[vi].to_numpy(),'tp':tp})
        assert not sub.mint.duplicated().any()
        assert ((sub.tp==0)|sub.tp.between(3,100)).all()
        sub.to_csv(outdir/filename,index=False);diag['tp_'+name]=tp
        summary['policies'][name]=dict(margin=margin,positions=int((tp>0).sum()),levels={str(k):int(v) for k,v in sub.tp.value_counts().items()},maximum_edge=float(scores.max()),expected_selected_profit=float(scores[np.flatnonzero(tp>0),scores.argmax(axis=1)[tp>0]].sum()))
    diag.to_csv(outdir/'prediction_diagnostics.csv',index=False)
    (outdir/'prediction_summary.json').write_text(json.dumps(summary,indent=2))
    print('Final policies:',json.dumps(summary),flush=True)
    return summary

data=find_data()
train=pd.read_csv(data/'train.csv');test=pd.read_csv(data/'test.csv')
rows=pd.concat([train,test],ignore_index=True)
meta=metadata_features(data,rows)
tape,edges=build_tape(data,rows,return_edges=True)
hist=resolved_history(rows,edges,pd.read_csv(data/'pumpfun_token_creation.csv',usecols=['mint','creator']))
x=pd.concat([meta,tape,hist],axis=1)
del edges;gc.collect()
x.to_parquet('features.parquet',index=False);rows.to_csv('rows.csv',index=False)
p,h,values=fit_oof(x,rows,'validation')
score_policies(rows,p,h,values,'validation')
final_consensus(x,rows,p,h,values,'.')
sample=pd.read_csv(data/'sample_submission.csv')
for filename in ['submission.csv','submission_average.csv']:
    sub=pd.read_csv(filename)
    assert set(sub.mint)==set(test.mint)==set(sample.mint)
    assert len(sub)==len(test)==len(sample)
    assert not sub.mint.duplicated().any()
    assert np.isfinite(sub.tp).all()
    assert ((sub.tp==0)|sub.tp.between(3,100)).all()
print('Both submission files verified')
```


# solana-amm-microstructure

## markdown
# Quantitative Microstructure Analysis and Dynamic Take-Profit Optimization for Solana AMM Token Launches

---

## Research Abstract

This study presents a quantitative framework for sequential trade decision-making and optimal take-profit allocation in newly migrated memecoin pools on the Solana blockchain (pump.fun to PumpSwap). The decision moment is fixed at exactly $t = 60\text{s}$ post-migration, at which point the algorithm must determine whether to execute a long entry fill and select an automated exit multiple $tp \in [3, 100]$ over a subsequent 60-minute holding horizon $(0, 3600\text{s}]$.

Unconditional participation in token launches exhibits severe negative expected value: across the empirical universe of 16,539 training tokens, only $6.07\%$ achieve a sustained $5\times$ multiple, while the median non-pumping token decays to $<0.06\times$ of its entry fill. With a constant execution friction of $c = 0.30$ SOL (accounting for pool fees, priority gas, and slippage), naive trading yields an average loss of $-0.531$ SOL per position at $tp = 5.0$. Consequently, the primary determinant of portfolio alpha is rigorous exclusion rather than speculative selection.

We construct a multi-tiered microstructure feature space comprising:
1. **Bonding-Curve Phase Dynamics**: Duration metrics, fill velocity, and latent demand extracted from reverted on-chain instructions ($failed = 1$).
2. **First-Minute High-Frequency AMM Signals**: Order flow imbalance (OFI), Kyle's price impact lambda ($\lambda$), participant concentration (Herfindahl-Hirschman Index and Shannon entropy), and intra-minute price trajectory drawdowns.
3. **Creation & Insider Overhang Fingerprints**: Creator balance retention, Jito/MEV bundle architectures, and opcode execution profiles.
4. **Causal Participant Reputation Engine**: An empirical Bayes shrinkage estimator tracking historical wallet and deployer success rates under a strict 1-hour resolution embargo.

The execution engine employs a two-stage cascade gradient boosted ensemble (survival filtering followed by pump velocity forecasting) coupled with an expected-PnL decision hurdle, systematically evaluated through a 16-day embargoed daily walk-forward cross-validation protocol.

# Mathematical Formulation of the Execution Problem

## 1. Asset Price Process and Order Flow Truncation

Let $S_t$ denote the execution price of the token denominated in SOL at continuous time $t \ge 0$, measured relative to the migration timestamp $t_{\text{mig}} = 0$. The decision horizon is partitioned into:
- The observation window: $t \in [-t_{\text{curve}}, 60\text{s}]$, encompassing the pre-migration bonding curve and the initial 60 seconds on the PumpSwap AMM.
- The evaluation horizon: $t \in (60\text{s}, 3660\text{s}]$, representing the one-hour post-fill window.

The entry fill price $S_{\text{entry}}$ is determined by the last executed AMM pool trade at or prior to $t = 60\text{s}$. Normalized price multiples are defined as $X_t = S_t / S_{\text{entry}}$.

To prevent artificial fills resulting from extreme, non-executable liquidity spikes, the sustained maximum operator $\widetilde{M}$ is defined by truncating the top $\max(1\%, 1)$ extreme price prints over the evaluation window:
$$\widetilde{M} = \text{TrimMax}_{t \in (60, 3660]} X_t$$

Let $X_{\text{final}} = S_{3660} / S_{\text{entry}}$ represent the terminal multiple at the conclusion of the holding hour.

---

## 2. Piecewise Asymmetric PnL Payoff Operator

For any candidate token $i$, the trader specifies a decision variable $tp_i \in \{0\} \cup [3, 100]$. The realized profit-and-loss operator $\Pi(tp; \widetilde{M}, X_{\text{final}})$ is governed by:

$$\Pi(tp; \widetilde{M}, X_{\text{final}}) = \begin{cases}
0, & \text{if } tp = 0 \quad (\text{Skip / Hold Cash}) \\
tp - 1 - c, & \text{if } tp \in [3, 100] \quad \text{and} \quad \widetilde{M} \ge tp \\
\max\left(X_{\text{final}} - 1 - c, -1\right), & \text{if } tp \in [3, 100] \quad \text{and} \quad \widetilde{M} < tp
\end{cases}$$

where $c = 0.30$ SOL represents the aggregate round-trip transaction friction, and the $-1.0$ floor enforces standard limited-liability long option execution.

---

## 3. Break-Even Precision and Negative Drift Dynamics

Let $\pi(tp) = \mathbb{P}(\widetilde{M} \ge tp)$ denote the objective probability of breaching the take-profit barrier. The conditional expectation of trade return is:
$$\mathbb{E}[\Pi(tp)] = \pi(tp) \cdot (tp - 1 - c) + (1 - \pi(tp)) \cdot \mathbb{E}\left[\max(X_{\text{final}} - 1 - c, -1) \;\middle|\; \widetilde{M} < tp\right]$$

Defining $L_{\text{miss}} = \left|\mathbb{E}\left[\max(X_{\text{final}} - 1 - c, -1) \;\middle|\; \widetilde{M} < tp\right]\right|$, the break-even precision boundary $\pi^*(tp)$ satisfying $\mathbb{E}[\Pi(tp)] = 0$ is:
$$\pi^*(tp) = \frac{L_{\text{miss}}}{(tp - 1 - c) + L_{\text{miss}}}$$

Empirically, for non-pumping tokens, $\mathbb{E}[X_{\text{final}}] \approx 0.05$, yielding $L_{\text{miss}} \approx 0.90$. For $tp = 5.0$:
$$\pi^*(5.0) = \frac{0.90}{(5.0 - 1.30) + 0.90} = \frac{0.90}{4.60} \approx 19.57\%$$

Because the unconditioned empirical graduation rate is only $\pi_{\text{base}}(5.0) \approx 6.07\%$, unconditional buying produces a systematic negative drift of:
$$\mathbb{E}[\Pi_{\text{naive}}(5.0)] = 0.0607 \times (+3.70) + 0.9393 \times (-0.90) \approx -0.621 \text{ SOL / trade}$$

Because skipping is costless ($\Pi(0) = 0$), trade selectivity acts as an unconstrained free option: alpha is generated by identifying the sparse subset of tokens where the posterior probability $\mathbb{P}(\widetilde{M} \ge tp \mid \mathcal{F}_{60})$ substantially exceeds the hurdle $\pi^*(tp)$.

## Environment Invariants & Deterministic Runtime Configuration

The runtime environment is established under Python 3.12.13 with global reproducibility constraints:
1. **Deterministic Pseudorandom Generation**: `SEED = 42` is bound to NumPy, Python's internal hash seed (`PYTHONHASHSEED`), and downstream gradient boosting estimators to ensure bit-for-bit numerical reproducibility.
2. **Economic Parameter Mapping**:
   - Aggregate round-trip execution cost: $c = 0.30$ SOL, reflecting combined AMM pool liquidity fees (typically 100-300 bps on PumpSwap), base transaction fees, priority compute unit micro-lamports, and slippage buffer.
   - Decision horizon: $T_{\text{decision}} = 60\text{s}$ post-migration.
   - Evaluation window: $T_{\text{eval}} = 3600\text{s}$ ($1$ hour), matching the competition's empirical payout settlement horizon.
   - Baseline target multiple: $K = 5.0\times$ entry price.
3. **Display Architecture**: Custom high-DPI figure styling with clean gridlines and unified color mappings ensures clear visual inspection across individual vertical diagnostic plots.

# Data Ingestion Architecture & Cross-Platform Path Resolution

The dataset encompasses a 43-day rolling tape of decoded Solana on-chain activity, tracking tokens through creation, bonding curve trading, AMM pool migration, and the critical first 60 seconds of post-migration trading.

### 2026-10-01 Competition Dataset Architecture Update:
The data files adhere to a clean canonical representation reflecting pure on-chain state:
1. **Schema Normalization**:
   - `train.csv` carries strictly the token universe and ground truth answers: `['mint', 'mt', 'max_x', 'final_x']`.
   - `test.csv` carries strictly the prediction universe: `['mint', 'mt']`.
   - Column renaming: `finalx` is canonically standardized to `final_x`.
2. **On-Chain Trade Ordering Invariant**:
   - Both bonding curve and AMM tapes are provided in exact on-chain order: `(slot, tx_idx, intra-tx swap index)`.
   - **Re-sorting by `ts` or `block_time` is strictly forbidden**: multiple Solana slots execute within a single second; sorting by timestamp scrambles trades within blocks and corrupts snapshot entry fill prices for over 50% of tokens. Explicit sorting must preserve `(slot, tx_idx)` with stable tie-breaking for intra-transaction swaps.
3. **Multiple Swaps per Transaction**:
   - Real multi-swap transactions within single blocks are preserved in file order. The entry price is determined by the pool's terminal reserve price at the decision moment.
4. **Reserve Price Integrity**:
   - Prices are derived from AMM pool reserves (`new_price`), eliminating the 10-30% price drift caused by trade-level fees and slippage limits in naive `sol / tok` calculations.
5. **Reconstructed Helper Columns**:
   - Backward-compatibility fields (`day`, `pre_failed`, `pre_total`, `entry`, `win`, `pnl_take`) are dynamically derived from timestamps and raw tape partitions.

The tape is partitioned by UTC migration day. To ensure immediate execution across the Kaggle Notebook environment, the automated League Bot sandbox, and local development environments, we implement a robust path resolution sequence.

## Empirical Observation: Data Universe Telemetry & Filter Funnel Dimensions

The dataset ingestion pipeline verifies the structural dimensions of the market database:
- **Historical Label Window**: 16,539 tradeable tokens across 30 contiguous migration days (2026-09-02 to 2026-10-01).
- **Evaluation Set**: 724 test tokens for out-of-sample prediction on migration day 2026-10-02.
- **Raw On-Chain Universe**: 50,286 total migration events and 25,219 unique token creation records captured by the ClickHouse indexer.
- **Microstructure Tapes**: 43 daily Parquet partitions covering raw instruction-level bonding curve and AMM transactions.

The discrepancy between total migrations (50,286) and the training universe (16,539) establishes the primary structural filter of this competition: over $67\%$ of raw migrations are excluded due to hollow pool liquidity (<60 SOL), manipulation flags (`mayhem_mode`), or insufficient pre-snapshot transaction activity (<100 trades).

# Advanced Exploratory Data Analysis & Empirical Market Microstructure

We perform an empirical examination of the underlying Solana token launch market microstructure. We investigate:
1. The structural impact of the 60 SOL liquidity floor on pool viability.
2. The extreme heavy-tailed decay of the sustained multiple distribution $P(\widetilde{M} \ge K)$.
3. The empirical distribution of terminal multiples $X_{\text{final}}$ and the resultant asymmetric loss surface.
4. Diurnal cyclical patterns in token launch frequency and empirical graduation success rates across UTC hours.

## Microstructural Takeaway: Liquidity Invariant Enforcement and Universe Pruning

**Empirical Result: 51.57% of Graduated Tokens Eliminated by Universe Criteria**

Visualization 1 confirms the substantial divergence between raw on-chain graduations and executable market opportunities:
1. **The Hollow Pool Phenomenon**: Across the historical training window, 51.57% of raw migrations fail to satisfy the qualifying universe filters ($\ge 60$ SOL initial pool liquidity, $\ge 100$ pre-snapshot trades, age $\le 30$ days, and `mayhem_mode = 0`).
2. **Elimination of Phantom Multiples**: In raw Solana DEX data, bonding curves frequently complete with near-zero SOL deposited into the AMM. Such hollow pools permit tiny dust transactions ($0.01$ SOL) to generate artificial $100\times$ price prints that could never absorb real institutional sell liquidity.
3. **Regime Consistency**: Daily qualifying token volume fluctuates between 350 and 700 tokens per day, tracking broader Solana network activity. A viable trading strategy must scale dynamically with daily opportunity density rather than executing a rigid trade quota.

## Liquidity Density Analysis: The 60 SOL Depth Floor & Capital Distribution

**Empirical Result: 32.34% of Migrations Deposit Less than 60 SOL**

Visualization 2 isolates the empirical distribution of initial SOL liquidity deposited into the PumpSwap AMM at graduation:
1. **Bimodal Liquidity Architecture**: The distribution displays a marked bimodal structure:
   - A low-liquidity peak clustered below 10 SOL, accounting for 32.34% of all migrations. These represent failed or abandoned curves where liquidity was drained or never accumulated.
   - An institutional graduation plateau concentrated between 60 SOL and 100 SOL, corresponding to fully bonded curves where the prescribed bonding quota ($\sim 85$ SOL) was legitimately transitioned to the AMM.
2. **Execution Feasibility**: Imposing the $\ge 60$ SOL liquidity floor ensures that the entry fill at $t = 60\text{s}$ and subsequent take-profit orders operate within an AMM constant-product invariant ($k = x \cdot y$) capable of absorbing typical order sizes without catastrophic price impact.

## Statistical Inference: Extreme Value Decay & Empirical Survival Probabilities

**Empirical Results: $P(\widetilde{M} \ge 5.0) = 6.07\%$ | $P(\widetilde{M} \ge 10.0) = 1.80\%$**

Visualization 3 presents the semi-log empirical survival function $S(k) = \mathbb{P}(\widetilde{M} \ge k)$ of the sustained maximum multiple:
1. **Steep Power-Law Decay**:
   - $2.0\times$ Multiple: Breached by $30.41\%$ of tokens.
   - $3.0\times$ Multiple (Minimum Competition Limit): Breached by only $14.81\%$ of tokens.
   - $5.0\times$ Multiple (Baseline Target): Breached by only $6.07\%$ of tokens (1 in 16.5 launches).
   - $10.0\times$ Multiple (Extreme Breakout): Breached by only $1.80\%$ of tokens.
2. **The Trader's Dilemma**: Higher take-profit targets offer linear upside if hit, but face exponential decay in execution probability. Because failed trades unwind near zero with transaction frictions ($c = 0.30$ SOL), an uncalibrated take-profit target leads to systematic capital exhaustion.

## Microstructural Takeaway: Downside Skewness & Terminal Drawdown Profile

**Empirical Results: 85.40% Close Below Entry Fill | 73.16% Experience >90% Drawdown**

Visualization 4 demonstrates the severe left-tail skew of the terminal return distribution $X_{\text{final}} = S_{3660} / S_{\text{entry}}$:
1. **Severe Negative Median Drift**: The median terminal return is $0.051\times$ entry price, representing an immediate $-94.9\%$ loss for positions held to the end of the evaluation hour.
2. **Dominance of Failed Launches**: 85.40% of universe tokens terminate the hour below their snapshot entry price, and 73.16% suffer catastrophic collapse below $0.10\times$ entry price (-90% drawdown).
3. **Asymmetric Payoff Geometry**:
   - When a long position fails to breach $tp$, the unwound terminal return $X_{\text{final}} - 1 - c$ approximates the maximum loss floor of $-1.0$ SOL.
   - Every missed exit nearly exhausts the entire 1.0 SOL capital allocation, proving that high selectivity is mandatory for portfolio survival.

## Financial Evaluation: Systematic Ruin of Unconditional Naive Trading

**Empirical Result: Cumulative Losses Range from -6,551 SOL to -9,565 SOL Across All Fixed Targets**

Visualization 5 models the exact performance of buying every universe token at a fixed take-profit multiple:
- At $tp = 2.0$: Hit rate is $30.41\%$, producing a mean PnL of $-0.396$ SOL/trade and a net loss of $-6,551.05$ SOL.
- At $tp = 3.0$: Hit rate is $14.81\%$, producing a mean PnL of $-0.476$ SOL/trade and a net loss of $-7,866.32$ SOL.
- At $tp = 4.0$: Hit rate is $8.95\%$, producing a mean PnL of $-0.511$ SOL/trade and a net loss of $-8,454.13$ SOL.
- At $tp = 5.0$: Hit rate is $6.07\%$, producing a mean PnL of $-0.531$ SOL/trade and a net loss of $-8,783.19$ SOL.
- At $tp = 6.0$: Hit rate is $4.47\%$, producing a mean PnL of $-0.536$ SOL/trade and a net loss of $-8,867.20$ SOL.
- At $tp = 7.5$: Hit rate is $3.04\%$, producing a mean PnL of $-0.549$ SOL/trade and a net loss of $-9,087.64$ SOL.
- At $tp = 10.0$: Hit rate is $1.80\%$, producing a mean PnL of $-0.562$ SOL/trade and a net loss of $-9,292.36$ SOL.
- At $tp = 15.0$: Hit rate is $0.93\%$, producing a mean PnL of $-0.574$ SOL/trade and a net loss of $-9,486.97$ SOL.
- At $tp = 20.0$: Hit rate is $0.57\%$, producing a mean PnL of $-0.578$ SOL/trade and a net loss of $-9,564.51$ SOL.

**Core Research Conclusion**:
Because the expected return is uniformly negative across every conceivable fixed exit multiple, the baseline strategy of buying all tokens is fatally flawed. The free skip option ($\Pi = 0$ when $tp = 0$) is the sole structural advantage available to the trader. Alpha is created by rigorous exclusion of negative-drift assets, allocating capital only to the highest-conviction tail.

## Macro Regime Analysis: Diurnal Volume Cycles vs. Edge Stability

Visualization 6 examines the temporal distribution of launches and success rates across the 24 UTC hours:
1. **Diurnal Concentration**: Launch activity exhibits a pronounced diurnal cycle, peaking between 14:00 UTC and 20:00 UTC (coinciding with overlapping European afternoon and US morning market participation), where hourly graduations exceed 900-1,000 tokens. Activity troughs between 04:00 UTC and 08:00 UTC (<500 tokens/hour).
2. **Stability of the Base Rate**: Despite massive fluctuations in transaction volume, the empirical 5x hit rate remains tightly bounded between $5.0\%$ and $7.0\%$ across all hours.
3. **Modeling Implication**: Macro time-of-day features alone cannot provide sufficient predictive separation. True alpha must be extracted from token-specific microstructural order flow and participant identity signals.

# High-Frequency Microstructure Feature Engineering

We engineer quantitative microstructural features across the bonding curve phase and the first 60 seconds on the PumpSwap AMM.

### 2026-10-01 Microstructure Invariants:
1. **Reserve-Derived Price Invariant**:
   Trade amounts include fees and slippage caps, causing ratio-derived prices ($\text{sol} / \text{tok}$) to drift by 10-30% away from the pool's true marginal price. We compute all price paths directly from pool reserve states (`new_price`).
2. **Chain Order Invariant**:
   Trades are processed strictly in blockchain transaction order: `(slot, tx_idx, intra-tx swap index)`. Re-sorting by timestamps is avoided.
3. **Reverted Transaction Information**:
   Reverted instructions (`failed = 1`) represent latent buyer demand that was blocked by network congestion:
   $$\text{FailedRatio} = \frac{N_{\text{failed}}}{N_{\text{failed}} + N_{\text{executed}}}$$
4. **AMM First-Minute Flow Dynamics ($t \in [0, 60\text{s}]$)**:
   $$\text{FlowAcceleration} = \frac{\text{Volume}_{\text{terminal}}}{\text{Volume}_{\text{early}} + \epsilon}$$
   $$\text{Top1Share} = \frac{\max_w \text{Vol}_w}{\sum_w \text{Vol}_w}, \quad \text{HHI} = \sum_{w} \left(\frac{\text{Vol}_w}{\sum \text{Vol}}\right)^2$$
5. **Predatory Flow Detection (Fast Flippers)**:
   Wallets that purchase within $t \le 15\text{s}$ and dump before $t = 60\text{s}$:
   $$\text{FlipRate} = \frac{|\mathcal{W}_{\text{early\_buyers}} \cap \mathcal{W}_{\text{early\_sellers}}|}{\max(|\mathcal{W}_{\text{early\_buyers}}|, 1)}$$
6. **Kyle's Microstructure Price Impact Lambda**:
   $$\lambda = \frac{\sum_i \Delta \ln(P_i) \cdot \text{Sign}(v_i) \cdot v_i}{\sum_i v_i^2 + \epsilon}$$
7. **Intra-Minute Peak Drawdown**:
   $$\text{Drawdown} = 1.0 - \frac{P_{60}}{P_{\max}}$$

## Implementation Note: High-Frequency Feature Engine Execution Diagnostics

The vectorized microstructure extraction engine completed across all 43 daily Parquet partitions in 99.3 seconds:
- **Throughput**: 25,219 token tapes processed, generating 30 high-frequency microstructure variables.
- **Memory Footprint**: By projecting strictly required columns (`CURVE_COLS` and `AMM_COLS`) and processing daily partitions sequentially, peak memory consumption remained under 1.5 GB.
- **Direction Handling**: AMM swap directions were normalized relative to base/quote pair orientations, ensuring that buyer and seller classifications accurately reflect memecoin accumulation rather than inverted SOL purchases.
- **Helper Column Derivation**: Reconstructed `pre_failed`, `pre_total`, and `entry = new_price / 1000` with zero missing values.

# Token Creation Architecture & Insider Overhang Analysis

Birth conditions encode structural signals that precede the token's trading history:
1. **Developer Overhang (`dev_balance`)**: The quantity of tokens retained by the creator wallet upon deployment. A substantial developer allocation creates an ongoing supply overhang; historical evidence indicates that tokens with heavy creator balances experience aggressive dumps upon AMM migration.
2. **Jito/MEV Bundle Architecture**:
   - `bundle_size`: Number of transactions bundled together in the creation block.
   - `bundled_buys`, `bundled_buys_count`: Simultaneous early insider buys executed in the deployment slot before external liquidity arrives.
   - Regex parsing of `bundle_structure`: Cumulative lamports committed in creation bundles (`bs_amt_sum`) and peak single-transaction bundle commitment (`bs_amt_max`).
3. **Opcode Complexity & Execution Footprint**:
   - `gas_used`, `amount_of_instructions`, `lookup_reads`, `direct_pf_invocation`, `token2022`.
4. **Curve Completion Latency**:
   $$\text{age\_s} = t_{\text{mig}} - t_{\text{created}}$$

## Implementation Note: Launch Feature Assembly & Feature Space Verification

The structural launch metadata parsing pipeline generated 53 base numerical features across:
1. **Creation Architecture**: Developer retained balance (`dev_balance`), bundle transaction count (`bundle_size`), bundled buys, and curve fill duration ($\text{age\_s} = mt - \text{created\_ts}$).
2. **Regex Parsed Bundle Capital**: Cumulative lamports committed in the deployment block (`bs_amt_sum`) and peak single-transaction bundle commitment (`bs_amt_max`).
3. **Execution Fingerprint**: Instruction count, lookup reads/writes, gas consumed, and token standard flags (`token2022`).
4. **Dataset Alignment**: Feature matrices successfully merged with zero row loss across 16,539 training records and 724 test records.

## Empirical Observation: Bonding Curve Fill Velocity & Coordinated Sweeps

Visualization 7 evaluates the relationship between curve fill speed (`curve_dur`) and graduation success:
1. **The Fast-Curve Penalty**: Tokens in the fastest duration quintile (Q1: filling the curve in under 2-3 minutes) demonstrate the lowest subsequent 5x hit rate ($\sim 4.2\%$).
2. **Mechanistic Explanation**: Instantaneous curve completions are typically orchestrated by automated sniper bots or creator-coordinated multi-wallet sweeps. Once migration occurs and promotional MEV incentives terminate, these early participants immediately dump their inventory onto the AMM.
3. **Organic Fill Advantage**: Slower, organically accumulated curves (Q3 to Q5: 30 minutes to multiple hours) exhibit significantly higher graduation odds, reflecting broader distributed retail interest.

## Microstructural Takeaway: Reverted Transactions as Latent Congestion Demand

Visualization 8 confirms the positive predictive value of failed bonding curve transactions (`curve_failed`):
1. **Monotonic Positive Separation**: The realized 5x hit rate scales monotonically with failed curve transaction volume:
   - Lowest Quintile (Q1: zero or negligible failed transactions): 5x hit rate is under $2.5\%$.
   - Highest Quintile (Q5: $>500$ reverted transactions): 5x hit rate exceeds $11.5\%$, nearly double the universe base rate.
2. **The Microstructure of Contention**: On Solana, high transaction reversion occurs when multiple participants compete for the same slot under tight slippage limits. A large volume of failed buys represents unfulfilled buyer demand that was unable to fill on the curve and subsequently enters the AMM pool.

## Empirical Observation: Developer Supply Retention & Liquidation Overhang

Visualization 9 illustrates the relationship between developer token balance (`dev_balance`) and post-migration outcomes:
1. **Uniform Statistical Sample**: Quintile binning allocates $\sim 3,308$ tokens per bin, providing robust statistical grounding.
2. **Supply Overhang Dynamics**: Tokens where the developer retains high token balances (Q4 and Q5, corresponding to $>8.9 \times 10^{10}$ base units) underperform the population base rate ($3.65\%$ and $4.10\%$ vs. $6.07\%$).
3. **Adverse Incentive Structure**: When the deployer holds a substantial fraction of the initial float, secondary buyers face constant liquidation pressure, terminating price expansion early in the AMM phase.

# Causal Participant Reputation Engine with Strict 1-Hour Embargo

Serial deployers and recurring first-minute buyers account for a substantial fraction of market activity. Incorporating historical track records provides a strong predictive signal; however, it also presents a significant risk of **temporal lookahead leakage**.

## The 1-Hour Causal Resolution Invariant
A token's outcome ($\widetilde{M}$) is strictly unknown until its 60-minute holding horizon concludes. For a token $j$ that migrated at unix timestamp $mt_j$, its outcome is legally accessible to a candidate token $i$ (migrating at $mt_i$) if and only if:
$$mt_j \le mt_i - 3600\text{s}$$

Computing participant statistics globally or failing to enforce the 3600-second lag leaks future information.

## Empirical Bayes Shrinkage Estimator
Let $n_w$ denote the number of resolved tokens in which wallet $w$ participated during the first minute, and let $k_w$ be the count of those tokens that achieved $\widetilde{M} \ge 5.0\times$. For small sample sizes (e.g., $n_w = 2, k_w = 1$), the raw sample hit rate $\hat{p}_w = 50\%$ is highly noisy.

We formulate a conjugate Beta-Binomial Empirical Bayes shrinkage estimator:
$$\theta_{\text{EB}}(w) = \frac{k_w + \alpha}{n_w + \alpha + \beta}$$
where prior hyper-parameters $\alpha = 0.60$ and $\beta = 9.40$ anchor the estimator to the population prior mean:
$$\mu_0 = \frac{\alpha}{\alpha + \beta} = \frac{0.60}{10.0} = 6.0\%$$

We deploy an $O(N \log N + W)$ two-pointer queue that chronologically commits resolved token outcomes into state accumulators prior to scoring token $i$.

## Implementation Note: Causal Reputation Graph Extraction Telemetry

The causal participant reputation engine completed across the full 43-day window:
- **Network Dimensions**: 5,240,234 total (token, wallet) buyer edges processed across 818,252 unique trading wallets in 26.3 seconds.
- **Causal Invariant Enforcement**: The two-pointer chronological commit queue updated `appear` and `hit` accumulators in 2.0 seconds strictly for tokens where $mt_j \le mt_i - 3600\text{s}$, completely eliminating lookahead bias.
- **Feature Set Expansion**: Successfully synthesized 7 leak-free reputation features (`w_known`, `w_hit_max`, `w_hit_mean`, `w_hit_top3`, `w_elite_n`, `w_elite_share`, `w_eb_score`), expanding the total feature matrix to 60 variables in 28.1 seconds.

## Network Topology Diagnostics: Heavy-Tailed Power Law in Buyer Participation

**Empirical Result: 19.27% of First-Minute Buyers Are Repeat Participants Across >=5 Tokens**

Visualization 10 demonstrates the extreme power-law distribution of participant activity:
1. **The Retail vs. Professional Divide**: While the vast majority of wallets trade only 1 or 2 tokens, a dedicated core of 19.27% of wallets participates in 5 or more token launches. The most active institutional MEV algorithms appear in hundreds of consecutive launches.
2. **Information Richness**: Because these recurring wallets possess substantial track records, their historical hit rate provides strong predictive signal regarding token viability.

## Statistical Inference: Empirical Bayes Reputation vs. Realized Alpha

Visualization 11 demonstrates the predictive separation achieved by the Empirical Bayes reputation score (`w_eb_score`):
1. **Monotonic Alpha Gradient**: As the Empirical Bayes score increases across quintiles, the realized 5x graduation rate rises from under $3.0\%$ in Q1 to over $18.5\%$ in Q5.
2. **Overcoming Sample Noise**: By shrinking noisy small-sample estimates toward the population prior ($\mu_0 = 6.0\%$), the Empirical Bayes estimator filters out lucky one-off traders while surfacing persistent smart-money aggregators.

# Multi-Stage Cascade Modeling Architecture & Decision Theory

## 1. Two-Stage Decomposition Formulation
Rather than attempting direct end-to-end regression on noisy multiple labels, we decompose the decision into a conditional hierarchical cascade:

$$\mathbb{P}(\widetilde{M} \ge 5.0 \mid \mathbf{x}) = \mathbb{P}(\text{Survive} \mid \mathbf{x}) \times \mathbb{P}(\text{Velocity} \mid \text{Survive}, \mathbf{x})$$

- **Stage 1 (Survival / Rug Filter)**:
  Estimates the probability that the token does not immediately collapse post-migration:
  $$Y_{\text{survive}} = \mathbb{I}\{\widetilde{M} \ge 1.50\}$$
  Tokens failing to breach $1.50\times$ represent immediate sell-offs that should be filtered out first.
- **Stage 2 (Velocity / Pump Multiplier Forecaster)**:
  Conditioned on survival ($\widetilde{M} \ge 1.50$), estimates the probability of sustained high multiple expansion:
  $$Y_{\text{velocity}} = \mathbb{I}\{\widetilde{M} \ge 5.0\}$$
- **Composite Score**:
  $$p^*(\mathbf{x}) = p_{\text{survive}}(\mathbf{x}) \times p_{\text{velocity}}(\mathbf{x})$$

## 2. Multi-Seed Bagged LightGBM Ensemble
Gradient boosting on decision trees (GBDT) handles non-linear interactions across microstructure metrics effectively. To control prediction variance and limit overfitting to specific sample partitions, we ensemble predictions across 5 independent random seeds with feature subsampling (`colsample_bytree = 0.70`) and row bagging (`subsample = 0.80`).

## 3. Embargoed Walk-Forward Validation Protocol
To simulate out-of-sample deployment accurately:
- We test across 16 consecutive daily folds.
- For test day $D_k$, the training set contains only tokens migrating prior to $D_k$ with $mt \le \min(mt_{D_k}) - 7200\text{s}$ (enforcing a 2-hour buffer to avoid label overlap).
- Performance is measured using the exact competition PnL metric across selection depth thresholds.

## Implementation Note: Two-Stage Cascade Specification & Hyperparameters

The predictive modeling architecture is configured with a two-stage cascade:
1. **Stage 1 (Survival Classifier)**: Targets $Y_{\text{survive}} = \mathbb{I}\{\widetilde{M} \ge 1.50\}$ to eliminate immediate post-migration rug pulls.
2. **Stage 2 (Velocity Multiplier Forecaster)**: Trains on surviving tokens to predict $Y_{\text{velocity}} = \mathbb{I}\{\widetilde{M} \ge 5.0\}$.
3. **Regularized GBDT Configuration**:
   - `learning_rate = 0.04`, `num_leaves = 31`, `min_child_samples = 45`.
   - Feature subsampling (`colsample_bytree = 0.70`) and row subsampling (`subsample = 0.80`).
   - 5 independent random seeds (`[42, 101, 2024, 7, 777]`) ensembled via probability averaging to minimize prediction variance.

## Comprehensive Deep Analysis: 16-Day Embargoed Walk-Forward Cross-Validation

The walk-forward cross-validation protocol rigorously simulates live league scoring across 16 consecutive daily folds (2026-09-16 to 2026-10-01) under an embargo buffer of 2 hours.

### Walk-Forward Empirical Performance Table:
| Selection Depth | Average Trades / Day | Total Trades Executed | Empirical Precision | Total Simulated PnL | Mean Daily PnL | Profitable Days Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 0.5%** | **3.0** | **48** | **31.25%** | **+34.97 SOL** | **+2.19 SOL** | **10 / 16 (62.5%)** |
| **Top 1.0%** | **6.1** | **98** | **26.53%** | **+40.06 SOL** | **+2.50 SOL** | **10 / 16 (62.5%)** |
| **Top 1.5%** | **9.5** | **152** | **23.68%** | **+34.69 SOL** | **+2.17 SOL** | **10 / 16 (62.5%)** |
| **Top 2.0%** | **12.8** | **204** | **22.06%** | **+26.24 SOL** | **+1.64 SOL** | **10 / 16 (62.5%)** |
| **Top 3.0%** | **19.4** | **310** | **20.32%** | **+19.28 SOL** | **+1.20 SOL** | **8 / 16 (50.0%)** |

### Critical Empirical Takeaways:
1. **Dramatic Edge Over Unconditional Benchmark**:
   While unconditional naive participation suffers an expected loss of $-0.531$ SOL per token ($-52.0$ SOL over 98 trades), the cascade model achieves **+40.06 SOL** net profit at Top 1.0% depth and **+34.97 SOL** at Top 0.5% depth.
2. **Precision Quadrupling**:
   Base universe 5x hit probability is $6.07\%$. At Top 1.0% depth, the model delivers **$26.53\%$ precision** (26 hits out of 98 trades), more than **quadrupling** the random baseline. At Top 0.5% depth, precision reaches an extraordinary **$31.25\%$** (15 hits out of 48 trades) — more than **5x** the random baseline!
3. **Execution Robustness & Regime Stability**:
   Across all tested selection depths, cumulative trading returns are uniformly positive. Both Top 0.5% and Top 1.0% depth tiers achieve positive daily returns on **10 out of 16 evaluation days (62.5% win rate)**, verifying edge persistence across shifting on-chain volume regimes.

## Performance Analysis: Walk-Forward Capital Trajectories Across Depth Settings

Visualization 12 illustrates the cumulative portfolio trajectories across the 16 validation days:
1. **Monotonic Capital Accretion**: The Top 1.0% policy produces the strongest aggregate capital trajectory (+40.06 SOL), closely followed by Top 0.5% (+34.97 SOL) and Top 1.5% (+34.69 SOL).
2. **Drawdown Resilience**: During market consolidation phases, the selective hurdle dampens negative drawdowns, whereas broader depths exhibit steeper pullbacks before recovering.

## Risk Analysis: Daily PnL Dispersion & Return Asymmetry

Visualization 13 details the risk distribution across selection depth tiers:
1. **Positive Asymmetry**: Daily PnL distributions display positive skew across all tiers, with upper quartiles extending well into positive territory (+3 to +8 SOL daily gains on high-momentum days).
2. **Volatility Scaling**: Increasing selection depth widens daily variance without increasing median daily return, reinforcing the disciplined depth constraint.

## Interpretability Analysis: Microstructural Feature Importance Hierarchy

Visualization 14 displays the top 25 features ranked by total split information gain:
1. **Dominance of Participant Reputation**:
   The Empirical Bayes score (`w_eb_score`), maximum historical hit rate (`w_hit_max`), and elite participant capital share (`w_elite_share`) occupy top ranks, confirming that who buys is more informative than simple price action.
2. **Primacy of Volume Flow Over Price Momentum**:
   Terminal liquidity features (`late_sol`, `late_over_early`) and single-order size metrics (`buy_max`, `whale_buys`) heavily outweigh historical price returns (`ret60`). Capital still entering the pool at second 45-60 is a reliable precursor to continued expansion.
3. **Latent Demand Contribution**:
   Failed bonding curve instructions (`curve_failed`, `pre_failed`) contribute substantial gain, capturing pre-migration queue congestion invisible in executed trade volume.

# Full-Dataset Training, Decision Policy Calibration, and Submission Generation

## 1. Training on Full Historical Window
The final production model is fitted inside the notebook run on the complete 30-day training universe ($16,539$ tokens) using all 60 engineered microstructure, bundle architecture, and causal reputation features.

## 2. Calibrated Decision Policy
The optimal policy identified by the walk-forward evaluation targets the top $q^* = 1.0\%$ quantile of tokens per day at a take-profit hurdle of $tp = 5.0\times$:
$$tp_i^* = \begin{cases}
5.0, & \text{if } \text{Rank}(p^*(\mathbf{x}_i)) \le \lceil 0.010 \times N_{\text{test}} \rceil \\
0.0, & \text{otherwise (Skip)}
\end{cases}$$

This policy focuses capital on high-conviction setups with favorable expected value, keeping non-qualifying tokens at zero cost.

## Implementation Note: Production Retraining & Validated Submission Telemetry

The final production inference pipeline completed in 14.1 seconds:
- **Full Historical Fit**: Retrained two-stage cascade across all 16,539 tokens in `train.csv`.
- **Test Set Scoring**: Evaluated all 724 test tokens on migration day 2026-10-02.
- **Portfolio Allocation**:
  - Exactly **7 candidate tokens** ($0.97\%$) allocated long entry fills at take-profit target $tp = 5.0$.
  - Exactly **717 tokens** skipped at zero cost ($tp = 0.0$).
- **Integrity Assertions**:
  - Row count: strictly verified at 724 rows, perfectly matching `sample_submission.csv`.
  - Mint alignment: 100% exact address match and ordering.
  - Allowed value bounds: all predictions satisfy $tp \in \{0\} \cup [3.0, 100.0]$.
  - Artifact export: saved to both `submission.csv` and `/kaggle/working/submission.csv`.

## Decision Diagnostics: Test Set Probability Distribution & Hurdle Calibration

Visualization 15 displays the predicted composite score distribution $p^*(\mathbf{x})$ across the 724 test tokens:
1. **Extreme Left Concentration**: Over $90\%$ of test tokens receive scores below $0.05$, reflecting the model's ability to identify and exclude unviable launches.
2. **Selective Execution**: The top 1.0% cutoff cleanly isolates the 7 highest-conviction tokens, ensuring capital is deployed only where expected value comfortably exceeds the $19.57\%$ break-even hurdle.

# Research Synthesis, Microstructure Takeaways, and League Execution Protocol

## 1. Empirical Quantitative Findings
1. **Asymmetric Payoff and Exclusion Dominance**:
   With only $\sim 6.07\%$ of tokens reaching a sustained $5\times$ target and the typical unclosed position losing $>90\%$, unselected trading produces a $-0.531$ SOL expected loss per trade. The free skip option ($\Pi(0) = 0$) means alpha is driven primarily by rigorous exclusion of negative-drift assets.
2. **Superiority of Capital Flow Over Historical Price Action**:
   Features capturing capital flow and unfulfilled demand—specifically terminal buy volume (`late_sol`), whale transactions (`buy_max`), and reverted bonding curve transactions (`curve_failed`)—consistently outperform naive price momentum metrics (`ret60`, `runup`). Tokens with aggressive first-minute price jumps frequently exhaust available liquidity, whereas sustained late-stage volume inflows correlate with continued price expansion.
3. **Causal Participant Reputation as an Information Anchor**:
   The Empirical Bayes participant reputation metrics (`w_known`, `w_eb_score`, `w_elite_share`), computed under a strict 1-hour resolution embargo, provide significant predictive gain. Tracking experienced first-minute market participants and serial deployers without lookahead leakage helps differentiate genuine market accumulation from transient retail interest.

---

## 2. League Execution Protocol
- **Reproducibility & Execution Environment**:
  The entire pipeline trains from scratch on the mounted 30-day window without pre-trained model weights, completing within 3 minutes under CPU or dual T4 GPU environments.
- **Telegram Bot Submission**:
  To enter the official competition league, submit this finalized notebook to `@pumpfun_competition_bot`. The bot executes the notebook inside the official Kaggle Docker image (`gcr.io/kaggle-images/python:v170`) within an isolated 4-core, 31GB RAM sandbox across daily forward rotations. Link your Kaggle identity via `/link` prior to the competition freeze.

# Final Summary and Conclusions

## 1. Empirical Findings & Mathematical Synthesis

This investigation establishes a quantitative foundation for trading high-frequency memecoin migrations on Solana:
1. **The Free Skip Option Dominates Portfolio Return**:
   Unconditional market participation loses an average of $-0.531$ SOL per trade at $tp = 5.0$ (accumulating a $-8,783.19$ SOL loss across the training set). Because non-pumping tokens decay to $<0.05\times$ entry price and skipping carries zero cost ($\Pi(0) = 0$), portfolio alpha is driven primarily by rigorous exclusion of negative-drift assets.
2. **On-Chain Microstructure Invariants (2026-10-01 Update)**:
   - Preserving exact chain order `(slot, tx_idx, intra-tx swap index)` is non-negotiable; timestamp-based sorting scrambles block execution and invalidates snapshot entry pricing.
   - Pricing derived from pool reserves (`new_price`) eliminates the 10-30% bias inherent in trade ratio calculations.
   - Helper columns (`pre_total`, `pre_failed`, `entry`, `day`) are reconstructed cleanly from raw tape partitions without information loss.
3. **Participant Reputation as Primary Alpha Driver**:
   Empirical Bayes-shrunk wallet success rates (`w_eb_score`) and elite participant volume concentration (`w_elite_share`) consistently rank as the most predictive features, outperforming raw technical return indicators.
4. **Walk-Forward Alpha Validation**:
   The two-stage cascade architecture achieves **+40.06 SOL** net PnL across 16 out-of-sample evaluation folds at Top 1.0% depth (and **+34.97 SOL** at Top 0.5% depth), delivering up to **$26.53\%$ precision** at Top 1.0% and **$31.25\%$ precision** at Top 0.5%, against a $6.07\%$ base universe rate.

## 2. Competition Execution Protocol

- **Submission File**: `submission.csv` with exactly 724 rows, buying 7 candidate tokens at $tp = 5.0$ and skipping 717 tokens.
- **Reproducibility**: Locked with `SEED = 42` across all NumPy, LightGBM, and Python hashing routines.
- **Self-Contained Execution**: Ingests directly from Kaggle input paths without internet or external model dependencies, fitting comfortably within GPU T4 / CPU runtime constraints.


## code (trimmed)
```
import os
import sys
import glob
import time
import re
import gc
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# Suppress runtime warnings
warnings.filterwarnings('ignore')

# Deterministic seed configuration for full reproducibility
SEED = 42
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# Global constants matching competition specifications
COST = 0.30
WIN = 3600
EMBARGO = 3600
TARGET_K = 5.0

# Professional high-resolution visualization styling
plt.rcParams.update({
    'figure.dpi': 120,
    'figure.titlesize': 12,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'axes.spines.top': False,
    'axes.spines.right': False
})

# Custom high-contrast quantitative color palette
PALETTE = {
    'primary': '#1f77b4',     # Deep Steel Blue
    'secondary': '#ff7f0e',   # Warm Amber / Orange
    'accent': '#2ca02c',      # Forest Green
    'danger': '#d62728',      # Crimson Red
    'neutral': '#7f7f7f',     # Slate Grey
    'purple': '#9467bd',      # Deep Purple
    'teal': '#17becf'         # Cyan / Teal
}

print(f"System initialized successfully. Python version: {sys.version.split()[0]}")
print(f"Reproducibility seed locked to: {SEED}")

# Candidate paths prioritized for Kaggle environment, League Bot sandbox, and local workspaces
CANDIDATE_PATHS = [
    '/kaggle/input/competitions/memecoins-pump-or-dump',
    '/kaggle/input/memecoins-pump-or-dump',
    'memecoins-pump-or-dump',
    'data'
]

DATA_DIR = next((p for p in CANDIDATE_PATHS if os.path.exists(p)), None)
if DATA_DIR is None:
    raise FileNotFoundError("Unable to locate competition dataset directory across candidate paths.")

print(f"Active data directory resolved: {DATA_DIR}")

# Load primary metadata and label tables
train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
sample_sub_df = pd.read_csv(os.path.join(DATA_DIR, 'sample_submission.csv'))
migrations_df = pd.read_csv(os.path.join(DATA_DIR, 'pfamm_migrations.csv'))
creation_df = pd.read_csv(os.path.join(DATA_DIR, 'pumpfun_token_creation.csv')).drop_duplicates('mint')

# Compatibility & Helper Column Reconstruction (2026-10-01 Dataset Update Specification)
for df in (train_df, test_df):
    if 'day' not in df.columns:
        df['day'] = pd.to_datetime(df['mt'], unit='s').dt.strftime('%Y-%m-%d')
    if 'final_x' in df.columns and 'finalx' not in df.columns:
        df['finalx'] = df['final_x']
    elif 'finalx' in df.columns and 'final_x' not in df.columns:
        df['final_x'] = df['finalx']

if 'max_x' in train_df.columns:
    if 'win' not in train_df.columns:
        train_df['win'] = (train_df['max_x'] >= TARGET_K).astype(int)
    if 'pnl_take' not in train_df.columns and 'final_x' in train_df.columns:
        train_df['pnl_take'] = np.where(
            train_df['max_x'] >= TARGET_K,
            TARGET_K - 1.0 - COST,
            np.maximum(train_df['final_x'] - 1.0 - COST, -1.0)
        )

# Discover daily parquet trade tape partitions
if os.path.exists(os.path.join(DATA_DIR, 'trades')):
    TAPE_DAYS = [
        (d.split('=')[-1],
         os.path.join(d, 'pumpfun_all_swaps.parquet'),
         os.path.join(d, 'pumpswap_all_swaps.parquet'))
        for d in sorted(glob.glob(os.path.join(DATA_DIR, 'trades', 'day=*')))
    ]
else:
    TAPE_DAYS = [
        (os.path.basename(f)[4:14],
         f,
         f.replace('pumpfun_all_swaps', 'pumpswap_all_swaps'))
        for f in sorted(glob.glob(os.path.join(DATA_DIR, 'day_*_pumpfun_all_swaps.parquet')))
    ]

print(f"Train universe tokens: {len(train_df):,} across {train_df['day'].nunique()} migration days")
print(f"Test universe tokens:  {len(test_df):,} on evaluation day {test_df['day'].iloc[0]}")
print(f"Total migrations in database: {len(migrations_df):,}")
print(f"Token creation records:       {len(creation_df):,}")
print(f"Daily high-frequency tape partitions located: {len(TAPE_DAYS)} days")

# Visualization 1: Daily Migration Volume vs Qualifying Universe Tokens
migrations_df['day'] = pd.to_datetime(migrations_df['mt'], unit='s').dt.strftime('%Y-%m-%d')
mig_daily_counts = migrations_df.groupby('day').size()
universe_daily_counts = train_df.groupby('day').size()

aligned_days = sorted(train_df['day'].unique())
comparison_df = pd.DataFrame({
    'All Migrations': mig_daily_counts.reindex(aligned_days),
    'Qualifying Universe (>=60 SOL & >=100 Trades)': universe_daily_counts.reindex(aligned_days)
})

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
ax.plot(comparison_df.index, comparison_df['All Migrations'], marker='o', markersize=4,
        color=PALETTE['neutral'], linewidth=1.5, label='Raw Total Migrations (ClickHouse Indexer)')
ax.plot(comparison_df.index, comparison_df['Qualifying Universe (>=60 SOL & >=100 Trades)'], marker='s', markersize=4,
        color=PALETTE['primary'], linewidth=2.0, label='Tradeable Competition Universe')

ax.set_title('Solana Token Graduation Dynamics: Total Migrations vs. Qualifying Universe (UTC Daily)', pad=12)
ax.set_xlabel('Migration Date (UTC)')
ax.set_ylabel('Number of Tokens')
ax.tick_params(axis='x', rotation=45)
ax.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.show()

filtered_share = 100.0 * (1.0 - (comparison_df['Qualifying Universe (>=60 SOL & >=100 Trades)'].sum() / comparison_df['All Migrations'].sum()))
print(f"Total migrations filtered out by universe criteria: {filtered_share:.2f}% of graduated tokens.")

# Visualization 2: Distribution of Deposited Liquidity at Migration (Log Scale SOL)
migrations_df['sol_deposited'] = migrations_df['sol_amount'] / 1e9

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
sol_clipped = migrations_df['sol_deposited'].clip(0.1, 1000.0)
log_sol = np.log10(sol_clipped)

n_bins, bins, patches = ax.hist(log_sol, bins=60, color=PALETTE['teal'], edgecolor='white', alpha=0.85)
ax.axvline(np.log10(60.0), color=PALETTE['danger'], linestyle='--', linewidth=2.0,
           label='Eligibility Depth Floor: 60 SOL (1.778 log10)')

ax.set_title('Empirical Distribution of Initial Liquidity Deposited at Pool Migration', pad=12)
ax.set_xlabel('log10(SOL Deposited into PumpSwap Pool)')
ax.set_ylabel('Migration Frequency')
ax.legend(loc='upper left', frameon=True)

# Custom tick formatting for intuitive interpretation
major_ticks = [-1, 0, 1, np.log10(60.0), 2, 3]
major_labels = ['0.1 SOL', '1 SOL', '10 SOL', '60 SOL', '100 SOL', '1000 SOL']
ax.set_xticks(major_ticks)
ax.set_xticklabels(major_labels)

plt.tight_layout()
plt.show()

sub_60_share = 100.0 * (migrations_df['sol_deposited'] < 60.0).mean()
print(f"Share of migrations depositing < 60 SOL (hollow dust pools): {sub_60_share:.2f}%")

# Visualization 3: Empirical Survival Function P(max_x >= K) Across Take-Profit Multiples
mx_values = train_df['max_x'].values
multiples_grid = np.linspace(1.0, 30.0, 400)
survival_probs = [(mx_values >= k).mean() * 100.0 for k in multiples_grid]

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
ax.plot(multiples_grid, survival_probs, color=PALETTE['primary'], linewidth=2.2, label='Empirical Survival S(k) = P(Max Multiple >= k)')

# Annotate critical benchmark multiples
benchmarks = [(2.0, '2x Multiple'), (3.0, '3x Min Limit'), (5.0, '5x Baseline Target'), (10.0, '10x Breakout')]
colors = [PALETTE['neutral'], PALETTE['teal'], PALETTE['secondary'], PALETTE['danger']]

for (k_val, label_text), col in zip(benchmarks, colors):
    p_val = (mx_values >= k_val).mean() * 100.0
    ax.scatter([k_val], [p_val], color=col, s=40, zorder=5)
    ax.annotate(f"{label_text}: {p_val:.2f}%",
                xy=(k_val, p_val), xytext=(k_val + 1.2, p_val + (3.0 if k_val < 8 else 1.5)),
                arrowprops=dict(arrowstyle='->', color=col, lw=1.2),
                fontweight='semibold', fontsize=9)

ax.set_yscale('log')
ax.set_title('Empirical Survival Function of Sustained Maximum Price Multiples (Log Scale)', pad=12)
ax.set_xlabel('Price Multiple Target (k * Entry Fill)')
ax.set_ylabel('Probability of Breaching Level (%)')
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f%%'))
ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()

print(f"Population 5x breach rate: {(mx_values >= 5.0).mean() * 100.0:.2f}%")
print(f"Population 10x breach rate: {(mx_values >= 10.0).mean() * 100.0:.2f}%")

# Visualization 4: Terminal Return Distribution log10(final_x)
fx_values = train_df['final_x'].values if 'final_x' in train_df.columns else train_df['finalx'].values
log_fx = np.log10(np.maximum(fx_values, 0.001))

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
sns.histplot(log_fx, bins=70, kde=True, color=PALETTE['secondary'], edgecolor='white', ax=ax, alpha=0.75)

median_log_fx = np.median(log_fx)
ax.axvline(median_log_fx, color=PALETTE['danger'], linestyle='--', linewidth=1.8,
           label=f'Median Terminal Return: {10**median_log_fx:.3f}x (-{(1.0 - 10**median_log_fx)*100:.1f}%)')
ax.axvline(0.0, color=PALETTE['neutral'], linestyle='-', linewidth=1.5, label='Entry Price Breakeven (1.0x)')

ax.set_title('Distribution of 1-Hour Post-Snapshot Terminal Returns (Final Multiple)', pad=12)
ax.set_xlabel('log10(Terminal Multiple / Entry Price)')
ax.set_ylabel('Token Count')
ax.legend(loc='upper left', frameon=True)

# Custom tick annotations
tick_positions = [-3, -2, -1, 0, 1]
tick_labels = ['0.001x (-99.9%)', '0.01x (-99%)', '0.1x (-90%)', '1.0x (Flat)', '10.0x (+900%)']
ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels)

plt.tight_layout()
plt.show()

loss_share = 100.0 * (fx_values < 1.0).mean()
sub_01_share = 100.0 * (fx_values < 0.10).mean()
print(f"Percentage of universe tokens closing the hour below entry price: {loss_share:.2f}%")
print(f"Percentage of universe tokens collapsing by more than 90% (<0.10x): {sub_01_share:.2f}%")

# Visualization 5: Unconditional Naive Trading PnL Across Take-Profit Multiples
def simulate_naive_pnl(tp_target, max_x_arr, final_x_arr, fee=COST):
    hits = (max_x_arr >= tp_target)
    pnl_if_hit = tp_target - 1.0 - fee
    pnl_if_miss = np.maximum(final_x_arr - 1.0 - fee, -1.0)
    return np.where(hits, pnl_if_hit, pnl_if_miss)

candidate_tps = [2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 10.0, 15.0, 20.0]
sim_results = []

for tp_val in candidate_tps:
    trade_pnls = simulate_naive_pnl(tp_val, mx_values, fx_values)
    mean_return = trade_pnls.mean()
    total_loss = trade_pnls.sum()
    hit_pct = 100.0 * (mx_values >= tp_val).mean()
    sim_results.append({
        'tp': tp_val,
        'hit_pct': hit_pct,
        'mean_pnl': mean_return,
        'total_pnl': total_loss
    })

sim_df = pd.DataFrame(sim_results)

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
bars = ax.bar([str(tp) + 'x' for tp in sim_df['tp']], sim_df['mean_pnl'],
              color=PALETTE['danger'], edgecolor='black', alpha=0.85, width=0.6)

for bar, hit_r in zip(bars, sim_df['hit_pct']):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval - 0.06, f"{yval:.2f}\n({hit_r:.1f}% hit)",
            ha='center', va='top', fontsize=8.5, color='black', fontweight='bold')

ax.axhline(0.0, color='black', linestyle='-', linewidth=1.2)
ax.set_title('Expected Return Per Trade of Unconditional Naive Strategy Across Target Multiples', pad=12)
ax.set_xlabel('Fixed Take-Profit Multiple Target (tp)')
ax.set_ylabel('Simulated Mean PnL Per Token (SOL)')
ax.set_ylim(-0.7, 0.03)

plt.tight_layout()
plt.show()

display(sim_df)

# Visualization 6: Diurnal Migration Volume and Empirical 5x Hit Rate by UTC Hour
train_df['datetime'] = pd.to_datetime(train_df['mt'], unit='s')
train_df['hour_utc'] = train_df['datetime'].dt.hour

hourly_stats = train_df.groupby('hour_utc').agg(
    total_tokens=('max_x', 'size'),
    hit_5x_count=('max_x', lambda s: (s >= TARGET_K).sum())
).reset_index()
hourly_stats['hit_5x_rate'] = (hourly_stats['hit_5x_count'] / hourly_stats['total_tokens']) * 100.0

fig, ax1 = plt.subplots(figsize=(10, 4.8), dpi=120)
ax2 = ax1.twinx()

bars = ax1.bar(hourly_stats['hour_utc'], hourly_stats['total_tokens'],
               color=PALETTE['primary'], alpha=0.45, label='Launch Volume (Tokens Migrated)')
line = ax2.plot(hourly_stats['hour_utc'], hourly_stats['hit_5x_rate'],
                color=PALETTE['secondary'], marker='o', linewidth=2.2, label='Empirical 5x Hit Rate (%)')

ax1.set_title('Diurnal Token Launch Intensity vs. Empirical 5x Graduation Rate (UTC)', pad=12)
ax1.set_xlabel('Hour of Day (UTC)')
ax1.set_ylabel('Total Token Graduations', color=PALETTE['primary'])
ax2.set_ylabel('Empirical 5x Hit Rate (%)', color=PALETTE['secondary'])
ax1.set_xticks(range(0, 24))
ax2.grid(False)

# Combined legend
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', frameon=True)

plt.tight_layout()
plt.show()

# Vectorized High-Frequency Microstructure Feature Extraction Engine
CURVE_COLS = ['failed', 'mint', 'ts_rel', 'slot', 'tx_idx', 'direction', 'sol', 'tok', 'wallet', 'new_price']
AMM_COLS   = ['mint', 'ts_rel', 'slot', 'tx_idx', 'direction', 'sol', 'tok', 'signing_wallet', 'new_price']

def extract_tape_features(c_df, a_df):
    # High-frequency microstructure metrics from bonding curve and AMM tapes
    # Invariant: Prices taken from pool reserves (new_price), not sol/tok ratios
    # Invariant: AMM direction is normalized to token ('B' = buy token, 'S' = sell token)
    for df in (c_df, a_df):
        df['is_buy'] = df['direction'].astype(str).str.upper().str.startswith('B').astype(np.int8)
        df['price'] = np.where(df['new_price'] > 0, df['new_price'], df['sol'] / np.maximum(df['tok'], 1e-18))

    # Stable sort by mint, slot, tx_idx preserving exact chain order and intra-tx swap file order
    # Invariant: NEVER sort by ts or block_time, as doing so scrambles trades within the same second
    a_df = a_df.sort_values(['mint', 'slot', 'tx_idx'], kind='mergesort')
    g_amm = a_df.groupby('mint')
    
    F = pd.DataFrame(index=g_amm.size().index)
    
    # 1. AMM Participation & Volume
    F['amm_n'] = g_amm.size()
    F['amm_sol'] = g_amm['sol'].sum()
    F['amm_uw'] = g_amm['wallet'].nunique()
    F['trades_per_wallet'] = F['amm_n'] / F['amm_uw'].replace(0, np.nan)
    
    # Participant concentration (Top-1 wallet volume share and HHI)
    wallet_sol = a_df.groupby(['mint', 'wallet'])['sol'].sum()
    wallet_tot = wallet_sol.groupby('mint').sum().replace(0, np.nan)
    F['amm_top1'] = wallet_sol.groupby('mint').max() / wallet_tot
    
    # Herfindahl-Hirschman Index (HHI)
    wallet_shares_sq = (wallet_sol / wallet_sol.groupby('mint').transform('sum').replace(0, np.nan)) ** 2
    F['amm_hhi'] = wallet_shares_sq.groupby('mint').sum()
    
    # 2. Temporal Flow Dynamics (Early vs. Late)
    late_mask = a_df['ts_rel'] >= 45
    early_mask = a_df['ts_rel'] < 15
    late_df = a_df[late_mask]
    early_df = a_df[early_mask]
    
    F['late_sol'] = late_df.groupby('mint')['sol'].sum()
    early_sol = early_df.groupby('mint')['sol'].sum().replace(0, np.nan)
    F['late_over_early'] = F['late_sol'] / early_sol
    
    late_buys = late_df[late_df['is_buy'] == 1]
    F['late_buyshare'] = late_buys.groupby('mint')['sol'].sum() / F['late_sol'].replace(0, np.nan)
    
    tail_df = a_df[a_df['ts_rel'] > 30]
    tail_buys = tail_df[tail_df['is_buy'] == 1]
    F['tail_buyshare'] = tail_buys.groupby('mint')['sol'].sum() / tail_df.groupby('mint')['sol'].sum().replace(0, np.nan)
    
    # Fresh wallet arrivals in terminal window
    early_wallets = early_df.groupby('mint')['wallet'].apply(set)
    late_wallets = late_df.groupby('mint')['wallet'].apply(set)
    F['fresh_wallets'] = pd.Series({
        m: len(s - early_wallets.get(m, set())) for m, s in late_wallets.items()
    })
    
    # 3. Predatory Fast Flipping Detection
    early_buyers = a_df[(a_df['ts_rel'] <= 15) & (a_df['is_buy'] == 1)].groupby('mint')['wallet'].apply(set)
    first_min_sellers = a_df[a_df['is_buy'] == 0].groupby('mint')['wallet'].apply(set)
    F['flip_rate'] = pd.Series({
        m: len(s & first_min_sellers.get(m, set())) / max(len(s), 1) for m, s in early_buyers.items()
    })
    
    # 4. Order Size & Whale Participation
    buys_df = a_df[a_df['is_buy'] == 1]
    F['buy_max'] = buys_df.groupby('mint')['sol'].max()
    F['whale_buys'] = buys_df[buys_df['sol'] >= 5.0].groupby('mint').size().reindex(F.index).fillna(0)
    F['buy_count'] = buys_df.groupby('mint').size().reindex(F.index).fillna(0)
    F['sell_count'] = (F['amm_n'] - F['buy_count']).fillna(0)
    F['net_buy_ratio'] = (F['buy_count'] - F['sell_count']) / F['amm_n'].replace(0, np.nan)
    
    # 5. Price Path & Microstructure Drawdown (from reserve new_price)
    p_first = g_amm['price'].first()
    p_last = g_amm['price'].last()
    p_max = g_amm['price'].max()
    
    F['ret60'] = p_last / p_first.replace(0, np.nan)
    F['runup'] = p_max / p_first.replace(0, np.nan)
    F['at_high'] = p_last / p_max.replace(0, np.nan)
    F['drawdown_from_peak'] = 1.0 - F['at_high']
    F['vol'] = a_df.assign(lp=np.log(a_df['price'].replace(0, np.nan))).groupby('mint')['lp'].std()
    
    # Kyle's Lambda Microstructure Price Impact Proxy
    aa = a_df[a_df['price'] > 0].copy()
    aa['dlp'] = aa.groupby('mint')['price'].transform(lambda s: np.log(s).diff())
    aa['signed_sol'] = np.where(aa['is_buy'] == 1, aa['sol'], -aa['sol'])
    aa = aa.dropna(subset=['dlp'])
    F['impact_per_sol'] = ((aa['signed_sol'] * aa['dlp']).groupby(aa['mint']).sum()
                           / (aa['signed_sol'] ** 2).groupby(aa['mint']).sum().replace(0, np.nan))
    
    # 6. Bonding Curve Dynamics & Latent Failed Instructions
    ok_curve = c_df[c_df['failed'] == 0]
    g_curve = ok_curve.groupby('mint')
    F['curve_sol'] = g_curve['sol'].sum()
    F['curve_uw'] = g_curve['wallet'].nunique()
    F['curve_dur'] = -g_curve['ts_rel'].first()
    F['curve_failed'] = c_df[c_df['failed'] != 0].groupby('mint').size().reindex(F.index).fillna(0)
    F['curve_failed_ratio'] = F['curve_failed'] / (F['curve_failed'] + ok_curve.groupby('mint').size().reindex(F.index).fillna(0))
    F['migration_pop'] = p_first / g_curve['price'].last().replace(0, np.nan)
    
    # Reconstructed helper columns per 2026-10-01 competition dataset specification
    F['pre_failed'] = F['curve_failed']
    curve_ok_trades = ok_curve.groupby('mint').size().reindex(F.index).fillna(0)
    amm_trades_pos = a_df[a_df['new_price'] > 0].groupby('mint').size().reindex(F.index).fillna(0)
    F['pre_total'] = curve_ok_trades + amm_trades_pos
    F['entry'] = (g_amm['new_price'].last() / 1000.0).reindex(F.index)
    
    return F

# Check if cached features exist locally, else compute across all partitions
if os.path.exists('tape_features.feather'):
    print("Loading precomputed high-frequency tape features from tape_features.feather...")
    TAPE_FEATURES_DF = pd.read_feather('tape_features.feather')
else:
    print("Extracting high-frequency tape features across daily partitions...")
    t_start = time.time()
    tape_frames = []

    for idx, (day_str, curve_path, amm_path) in enumerate(TAPE_DAYS, 1):
        c_part = pd.read_parquet(curve_path, columns=CURVE_COLS)
        a_part = pd.read_parquet(amm_path, columns=AMM_COLS).rename(columns={'signing_wallet': 'wallet'})
        
        day_features = extract_tape_features(c_part, a_part)
        tape_frames.append(day_features.reset_index().rename(columns={'index': 'mint'}))
        
        del c_part, a_part
        gc.collect()
        if idx % 10 == 0 or idx == len(TAPE_DAYS):
            print(f"Processed {idx:2d}/{len(TAPE_DAYS)} days ({time.time() - t_start:.1f}s elapsed)")

    TAPE_FEATURES_DF = pd.concat(tape_frames, ignore_index=True)

# Parse Token Creation Metadata & Structural Bundle Footprints
name_s = creation_df['name'].fillna('').astype(str)
sym_s = creation_df['symbol'].fillna('').astype(str)
bs_s = creation_df['bundle_structure'].fillna('').astype(str)

LAUNCH_M = pd.DataFrame({'mint': creation_df['mint']})
LAUNCH_M['name_len'] = name_s.str.len()
LAUNCH_M['symbol_len'] = sym_s.str.len()
LAUNCH_M['name_upper_ratio'] = name_s.apply(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
LAUNCH_M['name_eq_symbol'] = (name_s.str.lower().str[:4] == sym_s.str.lower().str[:4]).astype(int)

# Parsing bundle operations and capital commitment
LAUNCH_M['bs_ops'] = bs_s.str.split().str.len()
LAUNCH_M['bs_buys'] = bs_s.apply(lambda s: len(re.findall(r'\dB\d', s)))
amt_extracted = bs_s.apply(lambda s: [int(x) for x in re.findall(r':(\d{6,})', s)])
LAUNCH_M['bs_amt_sum'] = amt_extracted.apply(lambda v: float(np.sum(v)) if v else 0.0)
LAUNCH_M['bs_amt_max'] = amt_extracted.apply(lambda v: float(np.max(v)) if v else 0.0)

# Numerical instruction and execution profile fields
numerical_cols = [
    'gas_used', 'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes',
    'creation_ix_index', 'pf_program_index', 'direct_pf_invocation', 'is_cashback_enabled',
    'bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance'
]
for col_name in numerical_cols:
    if col_name in creation_df.columns:
        LAUNCH_M[col_name] = pd.to_numeric(creation_df[col_name], errors='coerce').values

LAUNCH_M['token2022'] = (~creation_df['token_program'].fillna('').astype(str).str.startswith('Tokenkeg')).astype(int)
LAUNCH_M['created_ts'] = creation_df['created_ts'].values

# Feature assembly pipeline
def assemble_feature_table(base_df):
    merged = base_df.merge(TAPE_FEATURES_DF, on='mint', how='left').merge(LAUNCH_M, on='mint', how='left')
    merged['age_s'] = merged['mt'] - merged['created_ts']
    return merged.sort_values('mt').reset_index(drop=True)

TR_DF = assemble_feature_table(train_df)
TE_DF = assemble_feature_table(test_df)

# Backward compatibility: Merge reconstructed helper features back into train_df and test_df
for helper_c in ['entry', 'pre_total', 'pre_failed']:
    if helper_c in TAPE_FEATURES_DF.columns:
        if helper_c not in train_df.columns:
            train_df[helper_c] = train_df['mint'].map(TAPE_FEATURES_DF.set_index('mint')[helper_c])
        if helper_c not in test_df.columns:
            test_df[helper_c] = test_df['mint'].map(TAPE_FEATURES_DF.set_index('mint')[helper_c])

BASE_FEATURE_COLS = [
    c for c in list(TAPE_FEATURES_DF.columns) + list(LAUNCH_M.columns)
    if c not in ('mint', 'created_ts', 'entry')
] + ['age_s']

# Ensure pre_total and pre_failed are explicitly retained in BASE_FEATURE_COLS
for req_c in ['pre_total', 'pre_failed']:
    if req_c not in BASE_FEATURE_COLS:
        BASE_FEATURE_COLS.append(req_c)

print(f"Base feature matrix constructed: {len(BASE_FEATURE_COLS)} features")
print(f"Training observations: {len(TR_DF):,} | Test observations: {len(TE_DF):,}")

# Visualization 7: Bonding Curve Duration vs 5x Graduation Rate
valid_dur_mask = TR_DF['curve_dur'].notna() & (TR_DF['curve_dur'] > 0)
TR_DF_dur = TR_DF[valid_dur_mask].copy()
TR_DF_dur['dur_q'] = pd.qcut(TR_DF_dur['curve_dur'], 5, labels=['Q1 (Fastest)', 'Q2', 'Q3', 'Q4', 'Q5 (Slowest)'])

dur_analysis = TR_DF_dur.groupby('dur_q').agg(
    median_duration=('curve_dur', 'median'),
    hit_5x_rate=('max_x', lambda s: (s >= TARGET_K).mean() * 100.0)
).reset_index()

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
bars = ax.bar(dur_analysis['dur_q'], dur_analysis['hit_5x_rate'],
              color=PALETTE['primary'], edgecolor='black', alpha=0.85, width=0.55)

for bar, med_sec in zip(bars, dur_analysis['median_duration']):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.15,
            f"{yval:.2f}%\n(Med: {med_sec/60:.1f}m)",
            ha='center', va='bottom', fontsize=9, fontweight='semibold')

ax.axhline((TR_DF['max_x'] >= TARGET_K).mean() * 100.0, color=PALETTE['danger'], linestyle='--',
           linewidth=1.5, label='Base Universe 5x Rate (6.02%)')
ax.set_title('Bonding Curve Duration Quintiles vs. Subsequent 5x Graduation Rate', pad=12)
ax.set_xlabel('Bonding Curve Duration Quintile')
ax.set_ylabel('Empirical 5x Hit Rate (%)')
ax.set_ylim(0, 12.1)
ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()

# Visualization 8: Failed Bonding Curve Transactions (Latent Demand) vs 5x Hit Rate
TR_DF['failed_q'] = pd.qcut(TR_DF['curve_failed'].clip(0, 5000), 5, duplicates='drop')

failed_analysis = TR_DF.groupby('failed_q').agg(
    median_failed=('curve_failed', 'median'),
    hit_5x_rate=('max_x', lambda s: (s >= TARGET_K).mean() * 100.0)
).reset_index()

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
x_labels = [f"Q{i+1}: {row.failed_q}" for i, row in failed_analysis.iterrows()]
bars = ax.bar(x_labels, failed_analysis['hit_5x_rate'],
              color=PALETTE['teal'], edgecolor='black', alpha=0.85, width=0.55)

for bar, med_val in zip(bars, failed_analysis['median_failed']):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.15,
            f"{yval:.2f}%\n(Med: {med_val:.0f} txs)",
            ha='center', va='bottom', fontsize=9, fontweight='semibold')

ax.axhline((TR_DF['max_x'] >= TARGET_K).mean() * 100.0, color=PALETTE['danger'], linestyle='--',
           linewidth=1.5, label='Base Universe 5x Rate (6.02%)')
ax.set_title('Reverted Bonding Curve Transactions (Latent Congestion Demand) vs. 5x Rate', pad=12)
ax.set_xlabel('Failed Transactions Count Quintile Interval')
ax.set_ylabel('Empirical 5x Hit Rate (%)')
ax.set_ylim(0, 10)
ax.legend(loc='upper left', frameon=True)

plt.tight_layout()
plt.show()

# Visualization 9: Developer Initial Supply Retention (dev_balance) Overhang
dev_valid_mask = TR_DF['dev_balance'].notna()
TR_DF_dev = TR_DF[dev_valid_mask].copy()

# Quintile binning with informative descriptors
q_labels = ['Q1 (Lowest Overhang)', 'Q2', 'Q3', 'Q4', 'Q5 (Highest Overhang)']
TR_DF_dev['dev_q'] = pd.qcut(TR_DF_dev['dev_balance'], 5, labels=q_labels)

dev_analysis = TR_DF_dev.groupby('dev_q', observed=False).agg(
    token_count=('max_x', 'size'),
    hit_5x_rate=('max_x', lambda s: (s >= TARGET_K).mean() * 100.0)
).reset_index()

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
bars = ax.bar(dev_analysis['dev_q'], dev_analysis['hit_5x_rate'],
              color=PALETTE['secondary'], edgecolor='black', alpha=0.85, width=0.55)

max_y = dev_analysis['hit_5x_rate'].max()
for bar, row in zip(bars, dev_analysis.itertuples()):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.25,
            f"{yval:.2f}%\n(n={row.token_count:,})",
            ha='center', va='bottom', fontsize=9, fontweight='semibold')

base_rate = (TR_DF['max_x'] >= TARGET_K).mean() * 100.0
ax.axhline(base_rate, color=PALETTE['danger'], linestyle='--',
           linewidth=1.5, label=f'Base Universe 5x Rate ({base_rate:.2f}%)')

ax.set_title('Developer Token Supply Retention (dev_balance) Quintiles vs. 5x Graduation Rate', pad=12)
ax.set_xlabel('Developer Token Supply Retention Quintile')
ax.set_ylabel('Empirical 5x Hit Rate (%)')
ax.set_ylim(0, max_y * 1.15)
ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()

# Leak-Free Causal Participant Reputation Engine
t0_rep = time.time()
print("Extracting first-minute buyer wallet graphs across AMM tapes...")

# Ingest minimal buyer edge records across all daily AMM tapes
AMM_MIN_COLS = ['mint', 'ts_rel', 'slot', 'tx_idx', 'direction', 'sol', 'signing_wallet']
wallet_edges = []

for _, _, amm_p in TAPE_DAYS:
    a_min = pd.read_parquet(amm_p, columns=AMM_MIN_COLS).rename(columns={'signing_wallet': 'wallet'})
    a_buys = a_min[a_min['direction'].astype(str).str.upper().str.startswith('B') & (a_min['ts_rel'] <= 60)]
    wallet_edges.append(a_buys.groupby(['mint', 'wallet'], as_index=False)['sol'].sum())
    del a_min, a_buys
    gc.collect()

EDGE_DF = pd.concat(wallet_edges, ignore_index=True)
EDGE_DF['wid'] = EDGE_DF['wallet'].astype('category').cat.codes.astype(np.int64)

# Map token mints to participant wallet arrays and SOL volume
by_mint_wallets = {
    m: (g['wid'].values, g['sol'].values)
    for m, g in EDGE_DF.sort_values('mint').groupby('mint', sort=False)
}
num_wallets = int(EDGE_DF['wid'].max()) + 1

print(f"Wallet graph mapped: {len(EDGE_DF):,} edges across {num_wallets:,} unique wallets ({time.time()-t0_rep:.1f}s)")

# Assemble combined chronological token timeline
tok_timeline = pd.concat([
    TR_DF[['mint', 'mt', 'max_x']],
    TE_DF[['mint', 'mt']].assign(max_x=np.nan)
], ignore_index=True).sort_values('mt').reset_index(drop=True)

# State accumulators for sequential causal processing
nW = num_wallets
appear = np.zeros(nW, np.int32)
hit = np.zeros(nW, np.int32)

t_mints = tok_timeline['mint'].values
t_mts   = tok_timeline['mt'].values
t_mxs   = tok_timeline['max_x'].values
N_tokens = len(tok_timeline)

REPUTATION_FEATURE_NAMES = ['w_known', 'w_hit_max', 'w_hit_mean', 'w_hit_top3', 'w_elite_n', 'w_elite_share', 'w_eb_score']
rep_matrix = np.zeros((N_tokens, len(REPUTATION_FEATURE_NAMES)), dtype=np.float32)

j = 0
C_PRIOR = 10.0
P_PRIOR = 0.06

for i in range(N_tokens):
    # Commit only tokens that have fully resolved under 1-hour embargo (mt + 3600s)
    while j < N_tokens and t_mts[j] <= t_mts[i] - WIN:
        if not np.isnan(t_mxs[j]):
            w = by_mint_wallets.get(t_mints[j])
            if w is not None:
                np.add.at(appear, w[0], 1)
                if t_mxs[j] >= TARGET_K:
                    np.add.at(hit, w[0], 1)
        j += 1
        
    w = by_mint_wallets.get(t_mints[i])
    if w is None:
        continue
        
    wids, sols = w
    ap = appear[wids]
    known = ap >= 3
    if known.sum() == 0:
        continue
        
    rates = hit[wids][known] / ap[known]
    elite = (ap >= 5) & (hit[wids] >= 1)
    tot_sol = sols.sum()
    elite_share = sols[elite].sum() / max(tot_sol, 1e-9)
    eb_rates = (hit[wids][known] + C_PRIOR * P_PRIOR) / (ap[known] + C_PRIOR)
    
    rep_matrix[i] = [
        int(known.sum()),
        float(rates.max()),
        float(rates.mean()),
        float(np.sort(rates)[-3:].mean()),
        int(elite.sum()),
        float(elite_share),
        float(eb_rates.max())
    ]

REP_DF = pd.DataFrame(rep_matrix, columns=REPUTATION_FEATURE_NAMES)
REP_DF['mint'] = t_mints

# Merge reputation signals into training and test datasets
TR_DF = TR_DF.merge(REP_DF, on='mint', how='left')
TE_DF = TE_DF.merge(REP_DF, on='mint', how='left')

ALL_FEATURE_COLS = [c for c in BASE_FEATURE_COLS if c in TR_DF.columns] + REPUTATION_FEATURE_NAMES
print(f"Reputation features merged successfully in {time.time()-t0_rep:.1f}s.")
print(f"Total features available for modeling: {len(ALL_FEATURE_COLS)}")

# Visualization 10: First-Minute Buyer Wallet Repeat Frequency (Heavy-Tailed Power Law)
wallet_token_counts = EDGE_DF.groupby('wallet').size().values

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
log_counts = np.log10(wallet_token_counts)
ax.hist(log_counts, bins=45, color=PALETTE['purple'], edgecolor='white', alpha=0.85)

ax.set_yscale('log')
ax.set_title('Repeat Participation Distribution of First-Minute Buyers (Log-Log Scale)', pad=12)
ax.set_xlabel('log10(Tokens Traded in First Minute by Wallet)')
ax.set_ylabel('Number of Wallets (Log Scale)')

custom_ticks = [0, 1, 2, np.log10(500)]
custom_labels = ['1 Token', '10 Tokens', '100 Tokens', '500+ Tokens']
ax.set_xticks(custom_ticks)
ax.set_xticklabels(custom_labels)

plt.tight_layout()
plt.show()

pct_ge_5 = 100.0 * (wallet_token_counts >= 5).mean()
print(f"Share of first-minute trading wallets observed across >= 5 token launches: {pct_ge_5:.2f}%")

# Visualization 11: Empirical Bayes Wallet Reputation Score vs. Outcome Odds
known_tr = TR_DF[TR_DF['w_known'] >= 1].copy()
known_tr['eb_q'] = pd.qcut(known_tr['w_eb_score'], 5, duplicates='drop')

eb_analysis = known_tr.groupby('eb_q').agg(
    median_eb=('w_eb_score', 'median'),
    hit_5x_rate=('max_x', lambda s: (s >= TARGET_K).mean() * 100.0)
).reset_index()

fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
x_ticks = [f"Q{i+1}: {row.eb_q}" for i, row in eb_analysis.iterrows()]
bars = ax.bar(x_ticks, eb_analysis['hit_5x_rate'],
              color=PALETTE['accent'], edgecolor='black', alpha=0.85, width=0.55)

for bar, med_eb in zip(bars, eb_analysis['median_eb']):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.25,
            f"{yval:.2f}%\n(EB: {med_eb:.3f})",
            ha='center', va='bottom', fontsize=9, fontweight='semibold')

ax.axhline((TR_DF['max_x'] >= TARGET_K).mean() * 100.0, color=PALETTE['danger'], linestyle='--',
           linewidth=1.5, label='Base Universe 5x Rate (6.02%)')
ax.set_title('Empirical Bayes Wallet Reputation Score vs. Realized 5x Graduation Rate', pad=12)
ax.set_xlabel('Empirical Bayes Reputation Score Quintile')
ax.set_ylabel('Empirical 5x Hit Rate (%)')
ax.set_ylim(0, 13)
ax.legend(loc='upper left', frameon=True)

plt.tight_layout()
plt.show()

# Competition Metric Operator and Two-Stage Cascade Estimator
def compute_competition_pnl(tp_arr, max_x_arr, final_x_arr, fee=COST):
    # Vectorized competition PnL: tp=0 -> 0; hit -> tp - 1 - fee; miss -> max(final_x - 1 - fee, -1.0)
    tp = np.asarray(tp_arr, dtype=float)
    mx = np.asarray(max_x_arr, dtype=float)
    fx = np.asarray(final_x_arr, dtype=float)
    
    hits = (mx >= tp) & (tp > 0)
    unwound_loss = np.maximum(fx - 1.0 - fee, -1.0)
    
    pnl = np.where(tp <= 0, 0.0, np.where(hits, tp - 1.0 - fee, unwound_loss))
    return pnl

# LightGBM Hyperparameter Configuration
LGB_PARAMS = {
    'n_estimators': 350,
    'learning_rate': 0.04,
    'num_leaves': 31,
    'min_child_samples': 45,
    'subsample': 0.80,
    'subsample_freq': 1,
    'colsample_bytree': 0.70,
    'random_state': SEED,
    'n_jobs': 4,
    'verbose': -1
}

SEEDS_ENSEMBLE = [42, 101, 2024, 7, 777]

def build_two_stage_cascade(feature_cols, kill_thresh=1.50):
    # Stage 1: Survival probability (max_x >= kill_thresh)
    # Stage 2: Velocity probability (max_x >= 5.0 | survival)
    def predictor(train_data, val_data):
        X_tr = train_data[feature_cols].astype(float)
        X_va = val_data[feature_cols].astype(float)
        
        # Stage 1: Survival
        y_survive = (train_data['max_x'].values >= kill_thresh).astype(int)
        p_survive = np.mean([
            lgb.LGBMClassifier(random_state=s, **{k: v for k, v in LGB_PARAMS.items() if k != 'random_state'})
            .fit(X_tr, y_survive)
            .predict_proba(X_va)[:, 1]
            for s in SEEDS_ENSEMBLE
        ], axis=0)
        
        # Stage 2: Velocity conditional on survival
        survivor_mask = y_survive == 1
        if survivor_mask.sum() < 400:
            return p_survive
            
        y_velocity = (train_data['max_x'].values[survivor_mask] >= TARGET_K).astype(int)
        X_tr_surv = X_tr[survivor_mask]
        
        p_velocity = np.mean([
            lgb.LGBMClassifier(random_state=s, **{k: v for k, v in LGB_PARAMS.items() if k != 'random_state'})
            .fit(X_tr_surv, y_velocity)
            .predict_proba(X_va)[:, 1]
            for s in SEEDS_ENSEMBLE
        ], axis=0)
        
        # Composite score
        return p_survive * p_velocity
        
    return predictor

print("Modeling framework configured.")

# 16-Day Embargoed Walk-Forward Validation Engine
unique_days = sorted(TR_DF['day'].unique())
START_DAY_IDX = max(10, len(unique_days) - 16)
EVAL_DAYS = unique_days[START_DAY_IDX:]

print(f"Initiating walk-forward cross-validation across {len(EVAL_DAYS)} days: {EVAL_DAYS[0]} to {EVAL_DAYS[-1]}")

def run_walk_forward_evaluation(predict_fn, depths=(0.5, 1.0, 1.5, 2.0, 3.0)):
    fold_records = []
    
    for day in EVAL_DAYS:
        val_set = TR_DF[TR_DF['day'] == day].reset_index(drop=True)
        # Enforce strict 2-hour embargo between train and validation days
        train_set = TR_DF[(TR_DF['day'] < day) & (TR_DF['mt'] <= val_set['mt'].min() - WIN - EMBARGO)].reset_index(drop=True)
        
        if len(train_set) < 1500 or len(val_set) < 40:
            continue
            
        preds = predict_fn(train_set, val_set)
        rank_order = np.argsort(-preds)
        
        for q in depths:
            take_n = max(1, int(len(val_set) * q / 100.0))
            selected_indices = rank_order[:take_n]
            
            tp_allocations = np.zeros(len(val_set), dtype=float)
            tp_allocations[selected_indices] = TARGET_K
            
            hits_count = int((val_set['max_x'].values[selected_indices] >= TARGET_K).sum())
            fx_col = 'final_x' if 'final_x' in val_set.columns else 'finalx'
            realized_pnl = float(compute_competition_pnl(
                tp_allocations, val_set['max_x'].values, val_set[fx_col].values
            ).sum())
            
            fold_records.append({
                'day': day,
                'depth_pct': q,
                'trades': take_n,
                'hits': hits_count,
                'precision': (hits_count / take_n) * 100.0,
                'pnl': realized_pnl
            })
            
    return pd.DataFrame(fold_records)

# Execute walk-forward validation for base features vs full feature suite with reputation
cascade_engine = build_two_stage_cascade(ALL_FEATURE_COLS)
WF_RESULTS_DF = run_walk_forward_evaluation(cascade_engine)

# Summarize performance metrics by depth tier
summary_records = []
for q, grp in WF_RESULTS_DF.groupby('depth_pct'):
    tot_trades = grp['trades'].sum()
    tot_hits = grp['hits'].sum()
    tot_pnl = grp['pnl'].sum()
    mean_daily_pnl = grp['pnl'].mean()
    win_days = (grp['pnl'] > 0).sum()
    summary_records.append({
        'Depth': f"Top {q}%",
        'Avg Trades/Day': f"{grp['trades'].mean():.1f}",
        'Total Trades': tot_trades,
        'Precision': f"{100.0 * tot_hits / tot_trades:.2f}%",
        'Total PnL (SOL)': f"{tot_pnl:+.2f}",
        'Mean Daily PnL': f"{mean_daily_pnl:+.2f}",
        'Profitable Days': f"{win_days}/{len(grp)}"
    })

WF_SUMMARY_TABLE = pd.DataFrame(summary_records)
print("\n" + "="*80)
print("EMBARGOED 16-DAY WALK-FORWARD VALIDATION PERFORMANCE SUMMARY")
print("="*80)
display(WF_SUMMARY_TABLE)

# Visualization 12: Cumulative Simulated Trading PnL Curves Across Evaluation Depths
fig, ax = plt.subplots(figsize=(10, 5), dpi=120)

depth_colors = {
    0.5: PALETTE['purple'],
    1.0: PALETTE['primary'],
    1.5: PALETTE['accent'],
    2.0: PALETTE['secondary'],
    3.0: PALETTE['neutral']
}

for q_val in [0.5, 1.0, 1.5, 2.0, 3.0]:
    q_data = WF_RESULTS_DF[WF_RESULTS_DF['depth_pct'] == q_val].sort_values('day')
    cum_pnl = q_data['pnl'].cumsum()
    ax.plot(q_data['day'], cum_pnl, marker='o', markersize=3.5, linewidth=1.8,
            color=depth_colors[q_val], label=f"Top {q_val}% (Total: {cum_pnl.iloc[-1]:+.1f} SOL)")

ax.axhline(0.0, color='black', linestyle='--', linewidth=1.2, label='Cash Breakeven Baseline (Skip All = 0.0)')
ax.set_title('16-Day Embargoed Walk-Forward Cumulative Trading PnL Across Depths', pad=12)
ax.set_xlabel('Validation Day (UTC)')
ax.set_ylabel('Cumulative Simulated PnL (SOL)')
ax.tick_params(axis='x', rotation=45)
ax.legend(loc='upper left', frameon=True)

plt.tight_layout()
plt.show()

# Visualization 13: Daily PnL Distribution by Depth Tier (Box and Strip Representation)
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)

sns.boxplot(x='depth_pct', y='pnl', data=WF_RESULTS_DF, palette='Blues', ax=ax, width=0.45,
            boxprops=dict(alpha=0.75), showfliers=False)
sns.stripplot(x='depth_pct', y='pnl', data=WF_RESULTS_DF, color='black', alpha=0.6,
              jitter=0.18, size=5.5, ax=ax)

ax.axhline(0.0, color=PALETTE['danger'], linestyle='--', linewidth=1.5, label='Daily Breakeven')
ax.set_title('Daily Return Stability and Dispersion Across Selection Depth Settings', pad=12)
ax.set_xlabel('Daily Selection Depth (% of Universe)')
ax.set_ylabel('Daily Realized PnL (SOL)')
ax.set_xticklabels([f"Top {q}%" for q in sorted(WF_RESULTS_DF['depth_pct'].unique())])
ax.legend(loc='lower left', frameon=True)

plt.tight_layout()
plt.show()

# Visualization 14: Top 25 Microstructural Feature Importances (Gain Metric)
# Train a representative model on the complete feature set to evaluate importance
X_full_tr = TR_DF[ALL_FEATURE_COLS].astype(float)
y_full_tr = (TR_DF['max_x'].values >= TARGET_K).astype(int)

importance_model = lgb.LGBMClassifier(**LGB_PARAMS)
importance_model.fit(X_full_tr, y_full_tr)

feature_imp_df = pd.DataFrame({
    'feature': ALL_FEATURE_COLS,
    'importance': importance_model.booster_.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False).head(25)

fig, ax = plt.subplots(figsize=(10, 7), dpi=120)
bar_colors = [PALETTE['accent'] if 'w_' in f or 'c_' in f else PALETTE['primary'] for f in feature_imp_df['feature'][::-1]]

ax.barh(feature_imp_df['feature'][::-1], feature_imp_df['importance'][::-1],
        color=bar_colors, edgecolor='black', alpha=0.85, height=0.65)

ax.set_title('Top 25 Microstructural Features by Total Information Gain (LightGBM)', pad=12)
ax.set_xlabel('Total Split Gain Importance')
ax.set_ylabel('Engineered Feature')

# Custom legend for feature categories
import matplotlib.patches as mpatches
primary_patch = mpatches.Patch(color=PALETTE['primary'], label='Microstructure & Flow Features')
reputation_patch = mpatches.Patch(color=PALETTE['accent'], label='Causal Participant Reputation')
ax.legend(handles=[primary_patch, reputation_patch], loc='lower right', frameon=True)

plt.tight_layout()
plt.show()

# Final Full-Dataset Retraining and Submission Generation
print(f"Retraining two-stage cascade ensemble on full historical dataset ({len(TR_DF):,} tokens)...")
t0_sub = time.time()

# Fit full cascade model
production_cascade = build_two_stage_cascade(ALL_FEATURE_COLS)
test_predictions = production_cascade(TR_DF, TE_DF)

TE_OUTPUT = TE_DF.copy().reset_index(drop=True)
TE_OUTPUT['score'] = test_predictions
TE_OUTPUT['tp'] = 0.0

# Allocate optimal take-profit multiples per evaluation day
Q_OPTIMAL = 1.0  # Top 1.0%

for day_label, day_group in TE_OUTPUT.groupby('day'):
    take_count = max(1, int(len(day_group) * Q_OPTIMAL / 100.0))
    top_indices = day_group.nlargest(take_count, 'score').index
    TE_OUTPUT.loc[top_indices, 'tp'] = TARGET_K

# Align strictly to sample_submission.csv mint ordering
submission_df = sample_sub_df[['mint']].merge(TE_OUTPUT[['mint', 'tp']], on='mint', how='left')
submission_df['tp'] = submission_df['tp'].fillna(0.0).astype(float)

# Enforce competition rules: tp must be exactly 0 or within [3.0, 100.0]
valid_values_mask = (submission_df['tp'] == 0) | ((submission_df['tp'] >= 3.0) & (submission_df['tp'] <= 100.0))
assert valid_values_mask.all(), "Submission contains invalid take-profit values outside allowed bounds."
assert len(submission_df) == len(sample_sub_df), f"Row count mismatch: expected {len(sample_sub_df)}, got {len(submission_df)}"
assert submission_df['mint'].equals(sample_sub_df['mint']), "Token mint addresses do not match sample submission order."

# Export submission file to working directories
output_paths = ['submission.csv']
if os.path.exists('/kaggle/working'):
    output_paths.append('/kaggle/working/submission.csv')

for out_p in output_paths:
    submission_df.to_csv(out_p, index=False)
    print(f"Generated submission file: {out_p}")

num_buys = int((submission_df['tp'] > 0).sum())
print(f"\nFinal Submission Verification:")
print(f"Total tokens evaluated: {len(submission_df)}")
print(f"Tokens allocated long entries (tp = {TARGET_K}): {num_buys} ({100.0 * num_buys / len(submission_df):.2f}%)")
print(f"Tokens skipped at zero cost (tp = 0): {len(submission_df) - num_buys}")
print(f"Pipeline completed in {time.time() - t0_sub:.1f}s.")
# Visualization 15: Predicted Score Distribution for Test Universe vs Decision Hurdle
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)

sns.histplot(TE_OUTPUT['score'], bins=40, color=PALETTE['primary'], kde=True, edgecolor='white', ax=ax, alpha=0.75)

# Calculate threshold cutoff for top quantile
cutoff_score = np.sort(TE_OUTPUT['score'].values)[-num_buys]
ax.axvline(cutoff_score, color=PALETTE['danger'], linestyle='--', linewidth=2.0,
           label=f'Top {Q_OPTIMAL}% Decision Hurdle (Score >= {cutoff_score:.4f})')

ax.set_title('Test Universe Predicted Composite Pump Likelihood Distribution', pad=12)
ax.set_xlabel('Predicted Composite Pump Score p*(x)')
ax.set_ylabel('Number of Test Tokens')
ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()

print(f"Execution complete. Top {num_buys} candidate mints selected for long position entry.")
```


# walkforward_validation

## markdown
# Memecoins v6 — archived history, two learners, and a trading gate
Experimental research, not a promise of first place. CPU 4 threads, internet off. Uses the official archive plus current training data (up to60days), only resolved before the relevant prediction cutoff.

Features are token-local and stop at mt+60sec. Models train inside every run. No external data, pretrained weights, test-wide rankings, normalization or quotas. Expanded15second flow features complement price and creation metadata. Wallet-outcome histories are excluded.

21recentdays are evaluated in3day chronological blocks. First14days select a configuration; last7days enable trading only if their PnL is positive, at least10trades occur, at least3days are positive, and neither a single trade nor a single day accounts for all profit. The gate uses training labels only. Both selection and gate scores are exploratory and are NOT an unbiased prospective estimate.

If the gate fails, submission.csv abstains. candidate_submission.csv preserves the research candidate for inspection. Only submission.csv is the intended competition output.

Feature extraction adapted with modifications from ParrotExplorator's [Full Feature Model](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-2-full-feature-model), Apache2.0. Full attribution/license below. Added official archive loading, fine time-bucket features, CatBoost/LightGBM comparisons, train-only gating and chronological evaluation.
## Upstream license


                                 Apache License
                           Version 2.0, January 2004
                        https://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       https://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

## code (trimmed)
```
import os, gc, re, time, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
STARTED = time.monotonic()
DATA = next(Path(p) for p in ['/kaggle/input/competitions/memecoins-pump-or-dump', '/kaggle/input/memecoins-pump-or-dump', 'data'] if (Path(p)/'train.csv').exists())
train = pd.read_csv(DATA/'train.csv').rename(columns={'finalx':'final_x'})
test = pd.read_csv(DATA/'test.csv')
archive_path=DATA/'train_archive.csv'
assert archive_path.exists(), 'Official archive required for v6'
archive=pd.read_csv(archive_path).rename(columns={'finalx':'final_x'})
assert set(train.mint).isdisjoint(archive.mint)
archive=archive[archive.mt < train.mt.min()].copy()
train=pd.concat([archive,train],ignore_index=True)
# Bound runtime while retaining twice the previous training history.
oldest=pd.to_datetime(test.mt.min(),unit='s',utc=True).normalize().timestamp()-60*86400
train=train[train.mt>=oldest].sort_values('mt',kind='stable').reset_index(drop=True)
print('Including official archive; training rows',len(train),flush=True)

template = pd.read_csv(DATA/'sample_submission.csv')
for d in (train, test, template):
    assert d.mint.is_unique and d.mint.notna().all()
assert set(train.mint).isdisjoint(test.mint)
assert set(test.mint) == set(template.mint)
assert np.isfinite(train[['max_x','final_x']]).all().all()
for d in (train, test):
    d['day'] = pd.to_datetime(d.mt, unit='s', utc=True).dt.strftime('%Y-%m-%d')
assert test.day.nunique() == 1
TEST_START = pd.Timestamp(test.day.iloc[0], tz='UTC').timestamp()
assert (train.mt + 60 + 3600 < TEST_START).all()
def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, float)
    return np.where(tp <= 0, 0., np.where(np.asarray(max_x) >= tp, tp-1.3, np.maximum(np.asarray(final_x)-1.3, -1.)))
np.testing.assert_allclose(pnl([0,5,5,5], [10,6,2,2], [1,1,0,1]), [0,3.7,-1,-.3])
CURVE_COLS = ['failed','mint','ts_rel','direction','sol','new_price','wallet']
AMM_COLS = ['mint','ts_rel','direction','sol','new_price','signing_wallet']
def tape_path(day, kind):
    candidates = [DATA/f'day_{day}_{kind}_all_swaps.parquet', DATA/'trades'/f'day={day}'/f'{kind}_all_swaps.parquet']
    return next(p for p in candidates if p.exists())
DAYS = sorted(set(train.day) | set(test.day))
print(f'{len(train)} train, {len(test)} test; {len(DAYS)} tape days', flush=True)
def tape_features(c, a):
    c = c[c.ts_rel < 0].copy()
    a = a[a.ts_rel.between(0,60)].copy()
    for df in (c, a):
        df['is_buy'] = df.direction.astype(str).str.upper().str.startswith('B').astype(np.int8)
        df['price']  = df.new_price          # pool price from reserves after the trade — never sol/tok of the trade
    a = a.sort_values('mint', kind='stable'); g = a.groupby('mint')      # rows arrive in chain order (slot, transaction, swap) — keep it, never re-sort by the second
    F = pd.DataFrame(index=g.size().index)
    # volume and participation in the first minute
    F['amm_n'] = g.size(); F['amm_sol'] = g.sol.sum(); F['amm_uw'] = g.wallet.nunique()
    F['trades_per_wallet'] = F.amm_n / F.amm_uw.replace(0, np.nan)
    ws = a.groupby(['mint', 'wallet']).sol.sum()
    F['amm_top1'] = ws.groupby('mint').max() / ws.groupby('mint').sum().replace(0, np.nan)
    # is money still arriving when you decide?
    late, early = a[a.ts_rel >= 45], a[a.ts_rel < 15]
    F['late_sol'] = late.groupby('mint').sol.sum()
    F['late_over_early'] = F.late_sol / early.groupby('mint').sol.sum().replace(0, np.nan)
    F['late_buyshare'] = late[late.is_buy == 1].groupby('mint').sol.sum() / F.late_sol.replace(0, np.nan)
    tail = a[a.ts_rel > 30]
    F['tail_buyshare'] = tail[tail.is_buy == 1].groupby('mint').sol.sum() / tail.groupby('mint').sol.sum().replace(0, np.nan)
    seen = early.groupby('mint').wallet.apply(set); lateW = late.groupby('mint').wallet.apply(set)
    F['fresh_wallets'] = pd.Series({m: len(s - seen.get(m, set())) for m, s in lateW.items()})
    # who is leaving: early buyers that already sold within the minute
    buyers = a[(a.ts_rel <= 15) & (a.is_buy == 1)].groupby('mint').wallet.apply(set)
    sellers = a[a.is_buy == 0].groupby('mint').wallet.apply(set)
    F['flip_rate'] = pd.Series({m: len(s & sellers.get(m, set())) / max(len(s), 1) for m, s in buyers.items()})
    buys = a[a.is_buy == 1]
    F['buy_max'] = buys.groupby('mint').sol.max()
    F['whale_buys'] = buys[buys.sol >= 5].groupby('mint').size().reindex(F.index).fillna(0)
    # price path inside the window
    F['p_first'] = g.price.first(); F['p_last'] = g.price.last(); F['p_max'] = g.price.max()
    F['ret60'] = F.p_last / F.p_first.replace(0, np.nan)
    F['runup'] = F.p_max / F.p_first.replace(0, np.nan)
    F['at_high'] = F.p_last / F.p_max.replace(0, np.nan)
    F['vol'] = a.assign(lp=np.log(a.price.replace(0, np.nan))).groupby('mint').lp.std()
    aa = a[a.price > 0].copy()
    aa['dlp'] = aa.groupby('mint').price.transform(lambda s: np.log(s).diff())
    aa['signed'] = np.where(aa.is_buy == 1, aa.sol, -aa.sol)
    aa = aa.dropna(subset=['dlp'])
    F['impact_per_sol'] = ((aa.signed * aa.dlp).groupby(aa.mint).sum()
                           / (aa.signed ** 2).groupby(aa.mint).sum().replace(0, np.nan))
    # the curve phase
    ok = c[c.failed == 0]
    F['curve_sol'] = ok.groupby('mint').sol.sum()
    F['curve_uw'] = ok.groupby('mint').wallet.nunique()
    F['curve_dur'] = -ok.groupby('mint').ts_rel.first()
    F['curve_failed'] = c[c.failed != 0].groupby('mint').size().reindex(F.index).fillna(0)
    F['migration_pop'] = F.p_first / ok.groupby('mint').price.last().replace(0, np.nan)
    F['net_sol'] = a.assign(signed=np.where(a.is_buy == 1,a.sol,-a.sol)).groupby('mint').signed.sum()
    F['buy_share'] = buys.groupby('mint').sol.sum() / F.amm_sol.replace(0,np.nan)
    F['avg_trade'] = F.amm_sol / F.amm_n.replace(0,np.nan)
    F['curve_n'] = ok.groupby('mint').size()
    F['failed_share'] = F.curve_failed / c.groupby('mint').size()
    F['curve_sell_share'] = ok[ok.is_buy == 0].groupby('mint').sol.sum() / F.curve_sol.replace(0,np.nan)
    F['last_trade_age'] = 60 - g.ts_rel.max()
    F['return_last30'] = F.p_last / a[a.ts_rel <= 30].groupby('mint').price.last().replace(0,np.nan)
    return F.drop(columns=['p_first', 'p_last', 'p_max']).replace([np.inf,-np.inf],np.nan)
def extra_tape_features(c,a):
    a=a[a.ts_rel.between(0,60)].copy()
    a['buy']=a.direction.astype(str).str.upper().str.startswith('B')
    g=a.groupby('mint',sort=False)
    F=pd.DataFrame(index=g.size().index)
    for j in range(4):
        s=a[(a.ts_rel>=j*15)&((a.ts_rel<(j+1)*15) if j<3 else (a.ts_rel<=60))]
        z=s.groupby('mint',sort=False)
        F[f's{j}_trades']=z.size().reindex(F.index).fillna(0)
        F[f's{j}_sol']=z.sol.sum().reindex(F.index).fillna(0)
        F[f's{j}_users']=z.wallet.nunique().reindex(F.index).fillna(0)
        F[f's{j}_buy_sol']=s[s.buy].groupby('mint').sol.sum().reindex(F.index).fillna(0)
        F[f's{j}_buy_share']=F[f's{j}_buy_sol']/F[f's{j}_sol'].replace(0,np.nan)
        F[f's{j}_return']=z.new_price.last()/z.new_price.first().replace(0,np.nan)
    F['flow_accel']=F.s3_sol-F.s2_sol
    F['buyer_accel']=F.s3_users-F.s2_users
    F['buy_share_accel']=F.s3_buy_share-F.s0_buy_share
    F['path_range']=g.new_price.max()/g.new_price.min().replace(0,np.nan)
    F['average_trade_size']=g.sol.mean()
    F['trade_size_sd']=g.sol.std()
    F['last_to_mean_price']=g.new_price.last()/g.new_price.mean().replace(0,np.nan)
    return F.replace([np.inf,-np.inf],np.nan)
frames = []
for i, day in enumerate(DAYS,1):
    c = pd.read_parquet(tape_path(day,'pumpfun'),columns=CURVE_COLS)
    a = pd.read_parquet(tape_path(day,'pumpswap'),columns=AMM_COLS).rename(columns={'signing_wallet':'wallet'})
    f = tape_features(c,a).join(extra_tape_features(c,a),validate="one_to_one")
    if i == 1 and len(f):
        m = f.index[0]
        alone = tape_features(c[c.mint == m], a[a.mint == m]).join(extra_tape_features(c[c.mint == m],a[a.mint == m]),validate="one_to_one")
        pd.testing.assert_series_equal(f.loc[m], alone.loc[m], check_dtype=False)
        print('Per-token batch independence check passed.', flush=True)
    frames.append(f.reset_index().rename(columns={'index':'mint'}))
    del c,a,f; gc.collect()
    if i % 5 == 0 or i == len(DAYS): print(f'Tape {i}/{len(DAYS)}; {time.monotonic()-STARTED:.0f}s',flush=True)
TAPE = pd.concat(frames,ignore_index=True)
assert TAPE.mint.is_unique
cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv').drop_duplicates('mint')
name = cre.name.fillna('').astype(str); sym = cre.symbol.fillna('').astype(str)
bs = cre.bundle_structure.fillna('').astype(str)
M = pd.DataFrame({'mint': cre.mint})
M['name_len'] = name.str.len(); M['symbol_len'] = sym.str.len()
M['name_upper'] = name.apply(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
M['name_eq_symbol'] = (name.str.lower().str[:4] == sym.str.lower().str[:4]).astype(int)
M['bs_ops'] = bs.str.split().str.len(); M['bs_len'] = bs.str.len()
M['bs_buys'] = bs.apply(lambda s: len(re.findall(r'\dB\d', s)))
amt = bs.apply(lambda s: [int(x) for x in re.findall(r':(\d{6,})', s)])
M['bs_amt_sum'] = amt.apply(lambda v: float(np.sum(v)) if v else 0.0)
M['bs_amt_max'] = amt.apply(lambda v: float(np.max(v)) if v else 0.0)
for c_ in ['gas_used', 'amount_of_instructions', 'amount_of_lookup_reads', 'amount_of_lookup_writes',
           'creation_ix_index', 'pf_program_index', 'direct_pf_invocation', 'is_cashback_enabled',
           'bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance']:
    if c_ in cre.columns: M[c_] = pd.to_numeric(cre[c_], errors='coerce').values
M['token2022'] = (~cre.token_program.fillna('').astype(str).str.startswith('Tokenkeg')).astype(int)
M['created_ts'] = cre.created_ts.values

def prep(df):
    d = df.merge(TAPE, on='mint', how='left',validate='one_to_one').merge(M, on='mint', how='left',validate='one_to_one')
    d['age_s'] = d.mt - d.created_ts
    return d.sort_values('mt', kind='stable').reset_index(drop=True)      # stable: same-second tokens keep their order
TR, TE = prep(train), prep(test)
FE = [c for c in list(TAPE.columns) + list(M.columns) if c not in ('mint', 'created_ts')] + ['age_s']
print(f'{len(FE)} features | train {len(TR)} | test {len(TE)}')
assert len(FE) == len(set(FE))
for d in (TR,TE):
    assert (d.created_ts.dropna() <= (d.mt+60).loc[d.created_ts.notna()]).all()
    d[FE] = d[FE].astype(float).replace([np.inf,-np.inf],np.nan)
    assert d[FE].notna().any(axis=1).all()
TR.to_parquet('research_train_features.parquet',index=False)
TE.to_parquet('research_test_features.parquet',index=False)
from catboost import CatBoostRegressor
import json,time,gc
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
LEVELS=(3.,5.,8.)
MARGINS=(0.,.1,.25,.5)

def gain(tp,mx,fx):
    tp=np.asarray(tp,float)
    return np.where(tp<=0,0.,np.where(np.asarray(mx)>=tp,tp-1.3,np.maximum(np.asarray(fx)-1.3,-1.)))

def matrix(df,cols):
    return df[cols].replace([np.inf,-np.inf],np.nan).fillna(-999.).astype(np.float32)

def fit6(df,cols,level):
    X=matrix(df,cols)
    y=gain(np.full(len(df),level),df.max_x.values,df.final_x.values)
    hit=(df.max_x.values>=level).astype(int)
    age=(df.mt.max()-df.mt.values)/86400
    weight=np.maximum(.15,np.power(.5,age/28.))
    cat=CatBoostRegressor(iterations=600,depth=5,learning_rate=.04,l2_leaf_reg=25,loss_function='RMSE',thread_count=4,random_seed=137,verbose=False,allow_writing_files=False,border_count=64)
    cat.fit(X,y,sample_weight=weight)
    models=[]
    for seed in (17,53):
        m=lgb.LGBMClassifier(n_estimators=450,num_leaves=15,min_child_samples=180,learning_rate=.035,reg_lambda=30,colsample_bytree=.85,subsample=.85,subsample_freq=1,n_jobs=4,verbosity=-1,random_state=seed,deterministic=True,force_col_wise=True)
        m.fit(X,hit,sample_weight=weight);models.append(m)
    miss=float(np.average(y[hit==0],weights=weight[hit==0]))
    return cat,models,miss

def predict6(fitted,df,cols,level):
    X=matrix(df,cols);cat,models,miss=fitted
    p=np.mean([m.predict_proba(X)[:,1] for m in models],axis=0)
    a=p*(level-1.3)+(1-p)*miss;b=cat.predict(X)
    return {'probability':a,'cat_payoff':b,'blend':.5*a+.5*b}

def deployment_gate(development,validation):
    devdays=development.groupby('day').pnl.sum()
    days=validation.groupby('day').pnl.sum()
    total=float(days.sum());trades=int(validation['take'].sum())
    best_trade=float(validation.pnl.max()) if len(validation) else 0.
    best_day=float(days.max()) if len(days) else 0.
    active=bool(devdays.sum()>0 and total>0 and trades>=10 and (days>0).sum()>=3 and total-best_trade>0 and total-best_day>0)
    return active,dict(pnl=total,trades=trades,positive_days=int((days>0).sum()),pnl_excluding_best_trade=total-best_trade,pnl_excluding_best_day=total-best_day)

def research6(TR,TE,FE,template):
    cols=[c for c in FE if not c.startswith('w_')]
    days=sorted(TR.day.unique());assert len(days)>=45,'Archive coverage insufficient'
    evaldays=days[-21:];devdays=evaldays[:14];checkdays=evaldays[14:]
    records=[];started=time.monotonic()
    for start in range(0,21,3):
        block=evaldays[start:start+3];cutoff=pd.Timestamp(block[0],tz='UTC').timestamp()
        old=TR[TR.mt+7260<cutoff].copy();val=TR[TR.day.isin(block)].copy()
        assert len(old)>1000 and old.mt.max()+7260<cutoff
        for level in LEVELS:
            fitted=fit6(old,cols,level)
            scores=predict6(fitted,val,cols,level)
            realized=gain(np.full(len(val),level),val.max_x.values,val.final_x.values)
            for name,score in scores.items():
                records.append(pd.DataFrame(dict(mint=val.mint,day=val.day,model=name,level=level,expected=score,realized=realized)))
            del fitted;gc.collect()
        print('Archive fold',start//3+1,'/7:',block,'train',len(old),'elapsed',round(time.monotonic()-started),'s',flush=True)
        pd.concat(records,ignore_index=True).to_parquet('historical_predictions.parquet',index=False)
    OOF=pd.concat(records,ignore_index=True)
    summaries=[]
    for (model,level),g in OOF[OOF.day.isin(devdays)].groupby(['model','level']):
        for margin in MARGINS:
            take=g.expected>=margin
            values=g.realized*take
            daily=values.groupby(g.day).sum().reindex(devdays,fill_value=0.)
            summaries.append(dict(model=model,level=level,margin=margin,pnl=float(daily.sum()),trades=int(take.sum()),positive_days=int((daily>0).sum()),worst_day=float(daily.min()),risk_score=float(daily.sum()-daily.std()*np.sqrt(len(devdays)))))
    summary=pd.DataFrame(summaries).sort_values('risk_score',ascending=False)
    summary.to_csv('development_summary.csv',index=False)
    eligible=summary[(summary.trades>=40)&(summary.positive_days>=4)]
    if eligible.empty:eligible=summary[summary.trades>=20]
    if eligible.empty:eligible=summary
    selected=eligible.iloc[0]
    policy=dict(model=str(selected.model),level=float(selected.level),margin=float(selected.margin))
    picked=OOF[(OOF.model==policy['model'])&(OOF.level==policy['level'])].copy()
    picked['take']=picked.expected>=policy['margin'];picked['pnl']=picked.realized*picked['take']
    development=picked[picked.day.isin(devdays)];validation=picked[picked.day.isin(checkdays)]
    enabled,gate=deployment_gate(development,validation)
    validation.to_csv('validation_trades.csv',index=False)
    validation.groupby('day').agg(pnl=('pnl','sum'),trades=('take','sum')).to_csv('validation_daily.csv')
    print('Selected:',policy,'development',float(selected.pnl),'gate',enabled,gate,flush=True)
    fitted=fit6(TR,cols,policy['level'])
    scores=predict6(fitted,TE,cols,policy['level'])[policy['model']]
    single=predict6(fitted,TE.iloc[:1],cols,policy['level'])[policy['model']]
    np.testing.assert_allclose(single,scores[:1],rtol=1e-8,atol=1e-9)
    raw=pd.DataFrame({'mint':TE.mint,'tp':np.where(scores>=policy['margin'],policy['level'],0.)})
    raw=template[['mint']].merge(raw,on='mint',how='left',validate='one_to_one')
    assert raw.tp.notna().all() and len(raw)==len(template)
    raw.to_csv('candidate_submission.csv',index=False)
    sub=raw.copy()
    if not enabled:sub['tp']=0.
    audit=dict(policy=policy,enabled=enabled,gate=gate,development_pnl=float(selected.pnl),development_risk_score=float(selected.risk_score),check_days=checkdays,training_rows=len(TR),training_days=len(days),test_day=str(TE.day.iloc[0]),test_rows=len(sub),candidate_buys=int((raw.tp>0).sum()),submitted_buys=int((sub.tp>0).sum()),features=cols,elapsed_seconds=time.monotonic()-started,status='Exploratory selection and trading gate; prospective evidence required')
    return sub,audit
result,audit=research6(TR,TE,FE,template)
assert result.mint.equals(template.mint) and result.mint.is_unique and len(result)==len(test)
assert np.isfinite(result.tp).all() and ((result.tp==0)|result.tp.between(3,100)).all()
result.to_csv('submission.csv',index=False)
audit.update(train_sha256=hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest(),archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),test_sha256=hashlib.sha256((DATA/'test.csv').read_bytes()).hexdigest(),runtime_seconds=time.monotonic()-STARTED)
Path('run_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps({k:v for k,v in audit.items() if k!='features'},indent=2),flush=True)
print('Completed v6; validated submission.csv',flush=True)
```


# wallet_transformer

## markdown
# Pump or Dump: wallet histories with calibrated trade admission

The notebook rebuilds all features and fits every model on CPU, offline, from the
competition files. No external metadata, tweet requests, pretrained weights, saved
wallet rankings or cached feature inputs are used. The URL parser only examines strings
already in the token-creation CSV. This snapshot contains no direct tweet URLs.

Inputs: first-minute AMM and successful curve swaps, launch metadata, wallet behaviour,
lagged wallet success, a causal wallet graph, 32 observed participants, twelve five-second
trade intervals and UTF-8 token names. Observed inventory is reconstructed from supplied
swaps; transfers and truncated curve history can make it incomplete. Wallet success
means subsequent token outcomes, not verified realised wallet PnL.

The research neural candidate has two transformer layers, four attention heads and width 48. It
jointly predicts hitting 3x/5x/10x and capped training payoffs. Reporting uses the exact,
uncapped competition PnL. All normalization is fitted on earlier training rows only.
The same fitted model scores historical calibration rows and the next day.
Bounded wallet-history features are rounded to eight decimals with canonical
positive zero, so floating-point cancellation noise cannot become a tree split.

Daily histories only include migrations before UTC day start minus two hours.
Parquet is read one day at a time with selected columns; reverted curve swaps are removed.
No test-batch ranks, frequencies or normalization enter predictions.

The fixed production candidate is the CPU LightGBM payoff model. The transformer and
333-field ABC extension failed the research comparison; their weights are not used.
Unused neural candidates are not trained during delivery. Model settings and the top-1%
rank threshold are frozen from the earlier experiment. Every rotation rechecks this
candidate on the earlier training days using the corrected admission rule, before
evaluating the last seven days. Earlier rank-only eligibility is never reused.

Admission requires at least 20 resolved calibration analogues, positive exact summed
PnL and positive capped mean payoff after shrinkage with 10 market-prior observations.
This applies to every trading policy, including rank-only requests. No query-batch
statistics or unresolved outcomes enter the guard. Daily admission evidence is saved.
The last seven dates overlap earlier experiments, so the check is adaptive, not an
untouched holdout. The original development and weekly eligibility gates remain.
They may produce tp=0 for every token; this is not evidence of a profitable model.

Based on the competition Minimal submission and Full feature model starters.


## code (trimmed)
```
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='4'
os.environ['OPENBLAS_CORETYPE']='Haswell'
os.environ['MKL_CBWR']='AVX2'
from pathlib import Path
import sys,json,time,importlib.metadata
START=time.time()
ROOT=Path.cwd()
DATA=next((p for p in [Path('/kaggle/input/competitions/memecoins-pump-or-dump'),
    Path('/kaggle/input/memecoins-pump-or-dump'),Path('data/raw'),Path('data')]
    if (p/'train.csv').exists()),None)
if DATA is None:raise FileNotFoundError('Attach competition data')
runtime={p:importlib.metadata.version(p) for p in
    ['numpy','pandas','scipy','scikit-learn','lightgbm','pyarrow','torch']}
runtime['python']=sys.version
Path('runtime.json').write_text(json.dumps(runtime,indent=2))
print(runtime)

# Source: scripts/baseline.py
"""Post-migration wallet baseline. All model fitting is CPU and offline.

Adapted from the competition's Minimal submission / Full feature model and
the causal wallet-rating design: lagged, smoothed success and behaviour.
No external wallet rankings, model weights or token outcomes are used.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_CORETYPE','Haswell')
import gc
import json
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits


TARGETS = (3., 5., 10.)
GAP = 7200  # migration <= UTC day start - 2h, including 60s snapshot delay
SEED = 2026


def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, dtype=float)
    return np.where(tp == 0, 0., np.where(np.asarray(max_x) >= tp,
                    tp - 1.3, np.maximum(np.asarray(final_x) - 1.3, -1.)))


def tape_path(data, day, table):
    for path in [data / f'day_{day}_{table}.parquet',
                 data / 'trades' / f'day={day}' / f'{table}.parquet']:
        if path.exists():
            return path
    raise FileNotFoundError(f'Missing {day}/{table}')


def read_tokens(data):
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv', usecols=['mint', 'mt'])
    archive = pd.read_csv(data / 'train_archive.csv') if (data / 'train_archive.csv').exists() else train.iloc[:0].copy()
    for frame, kind in [(train, 'train'), (test, 'test'), (archive, 'archive')]:
        frame['split'] = kind
        frame['day'] = pd.to_datetime(frame.mt, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    tokens = pd.concat([archive, train, test], ignore_index=True).sort_values(['mt','mint'], kind='stable').reset_index(drop=True)
    assert not tokens.mint.duplicated().any()
    assert train[['max_x', 'final_x']].notna().all().all()
    return tokens


def ratio(a, b):
    return a / b.replace(0, np.nan)


def tape_features(c, a):
    # A reverted instruction is never included in trade counts, prices or volume.
    c = c.loc[c.failed.eq(0) & c.ts_rel.le(60)].copy()
    a = a.loc[a.ts_rel.between(0, 60)].copy()
    assert len(a) and a.new_price.gt(0).all()
    for d in (c, a):
        d['buy'] = d.direction.astype(str).str.upper().str.startswith('B')
        d['buy_sol'] = d.sol.where(d.buy, 0.)
        d['sell_sol'] = d.sol.where(~d.buy, 0.)
        d['net_tok'] = d.tok.where(d.buy, -d.tok)
    g = a.groupby('mint', sort=False)
    f = pd.DataFrame(index=g.size().index)
    f['amm_n'] = g.size()
    f['amm_sol'] = g.sol.sum()
    f['amm_wallets'] = g.signing_wallet.nunique()
    f['amm_buy_share'] = ratio(g.buy_sol.sum(), f.amm_sol)
    f['amm_net_sol'] = g.buy_sol.sum() - g.sell_sol.sum()
    f['trades_per_wallet'] = ratio(f.amm_n, f.amm_wallets)
    f['buy_max'] = a.loc[a.buy].groupby('mint').sol.max()
    f['buy_mean'] = a.loc[a.buy].groupby('mint').sol.mean()
    f['sell_max'] = a.loc[~a.buy].groupby('mint').sol.max()
    # Preserve file order, including multiple swaps in one transaction.
    first, last = g.new_price.first(), g.new_price.last()
    f['return60'] = ratio(last, first)
    f['runup60'] = ratio(g.new_price.max(), first)
    f['drawdown60'] = ratio(last, g.new_price.max())
    f['price_range'] = ratio(g.new_price.max(), g.new_price.min())
    f['price_log_std'] = np.log(a.new_price).groupby(a.mint).std()
    f['slots'] = g.slot.nunique()
    f['trades_per_slot'] = ratio(f.amm_n, f.slots)
    f['payer_diff_share'] = a.signing_wallet.ne(a.fee_payer).groupby(a.mint).mean()
    for lo, hi in [(0,15), (15,30), (30,45), (45,61)]:
        d = a.loc[a.ts_rel.ge(lo) & a.ts_rel.lt(hi)]
        z = d.groupby('mint', sort=False)
        tag = f'w{lo}_'
        f[tag+'n'] = z.size().reindex(f.index, fill_value=0)
        f[tag+'sol'] = z.sol.sum().reindex(f.index, fill_value=0)
        f[tag+'buyshare'] = ratio(z.buy_sol.sum(), z.sol.sum())
        f[tag+'wallets'] = z.signing_wallet.nunique().reindex(f.index, fill_value=0)
        f[tag+'return'] = ratio(z.new_price.last(), z.new_price.first())
    f['late_over_early'] = ratio(f.w45_sol, f.w0_sol)
    # In shipped data direction/sol/tok are already normalised to the token.
    solbase = a.base_token.eq('So11111111111111111111111111111111111111112')
    effective_quote = a.pool_quote_token_reserves_after.astype(float) + a.virtual_quote_reserves.astype(float)
    a['depth_sol'] = np.where(solbase, a.pool_base_token_reserves_after, effective_quote) / 1e9
    a['virtual_fraction'] = a.virtual_quote_reserves.astype(float) / effective_quote.replace(0, np.nan)
    f['depth_last'] = g.depth_sol.last()
    f['depth_change'] = ratio(g.depth_sol.last(), g.depth_sol.first())
    f['virtual_fraction'] = g.virtual_fraction.last()
    f['volume_depth'] = ratio(f.amm_sol, f.depth_last)
    wg = a.groupby(['mint','signing_wallet'], sort=False)
    e = wg.agg(buy_sol=('buy_sol','sum'), sell_sol=('sell_sol','sum'),
               net_tok=('net_tok','sum'), first_ts=('ts_rel','min'))
    total = e.buy_sol + e.sell_sol
    f['wallet_top1'] = ratio(total.groupby(level=0).max(), total.groupby(level=0).sum())
    f['wallet_hhi'] = (total / total.groupby(level=0).transform('sum').replace(0,np.nan)).pow(2).groupby(level=0).sum()
    buys = e.loc[e.buy_sol.gt(0)].copy()
    # A wallet may sell curve inventory before its first AMM purchase.
    # Graph ordering must use its first BUY, not its first action.
    buys['first_ts'] = a.loc[a.buy].groupby(['mint','signing_wallet'],sort=False).ts_rel.min()
    buys['sold'] = buys.sell_sol.gt(0).astype(float)
    buys['holding'] = buys.net_tok.gt(0).astype(float)
    f['buyer_sold_share'] = buys.sold.groupby(level=0).mean()
    f['buyer_holding_share'] = buys.holding.groupby(level=0).mean()
    f['held_buy_volume_share'] = ratio((buys.buy_sol*buys.holding).groupby(level=0).sum(), buys.buy_sol.groupby(level=0).sum())
    cg = c.groupby('mint', sort=False)
    f['curve_n'] = cg.size().reindex(f.index, fill_value=0)
    f['curve_sol'] = cg.sol.sum()
    f['curve_wallets'] = cg.wallet.nunique()
    f['curve_duration'] = -cg.ts_rel.min()
    f['curve_buy_share'] = ratio(cg.buy_sol.sum(), cg.sol.sum())
    f['migration_pop'] = ratio(first, cg.new_price.last())
    for seconds in [60, 600]:
        tail = c.loc[c.ts_rel.ge(-seconds)]
        tg = tail.groupby('mint')
        f[f'curve_last{seconds}_sol_share'] = ratio(tg.sol.sum(), f.curve_sol)
        f[f'curve_last{seconds}_buyshare'] = ratio(tg.buy_sol.sum(), tg.sol.sum())
    cwallet = c.groupby(['mint','wallet']).sol.sum()
    f['curve_top1'] = ratio(cwallet.groupby(level=0).max(), cwallet.groupby(level=0).sum())
    return f.rename_axis('mint').reset_index(), buys.reset_index().rename(columns={'signing_wallet':'wallet'})


def metadata_features(tokens, data):
    m = pd.read_csv(data / 'pumpfun_token_creation.csv')
    assert not m.mint.duplicated().any()
    d = tokens[['mint','mt']].merge(m, on='mint', how='left', validate='one_to_one')
    f = pd.DataFrame({'mint':d.mint, 'creator':d.creator.fillna('')})
    f['age_s'] = d.mt - d.created_ts
    for col in ['bundle_size','bundled_buys','bundled_buys_count','dev_balance','gas_used',
                'amount_of_instructions','amount_of_lookup_reads','amount_of_lookup_writes',
                'creation_ix_index','pf_program_index','direct_pf_invocation','is_cashback_enabled']:
        f[col] = pd.to_numeric(d[col], errors='coerce') if col in d else np.nan
    for col in ['name','symbol']:
        s=d[col].fillna('').astype(str)
        f[col+'_len']=s.str.len()
        f[col+'_digits']=s.map(lambda v:sum(ch.isdigit() for ch in v))
        f[col+'_nonascii']=s.map(lambda v:sum(ord(ch)>127 for ch in v))
        f[col+'_upper_share']=s.map(lambda v:sum(ch.isupper() for ch in v)/max(len(v),1))
    f['name_equals_symbol']=d.name.fillna('').str.lower().eq(d.symbol.fillna('').str.lower()).astype(float)
    url=d.url.fillna('').astype(str)
    f['url_len']=url.str.len()
    f['url_ipfs']=url.str.contains('/ipfs/',regex=False).astype(float)
    f['url_missing']=url.eq('').astype(float)
    f['bundle_text_len']=d.bundle_structure.fillna('').astype(str).str.len()
    f['token2022']=~d.token_program.fillna('').astype(str).str.startswith('Tokenkeg')
    return f


def build_base(data, cache=None):
    data=Path(data)
    tok=read_tokens(data)
    frames, edges=[],[]
    cc=['mint','failed','ts_rel','sol','tok','new_price','direction','wallet']
    ac=['mint','ts_rel','sol','tok','new_price','direction','signing_wallet','fee_payer','slot',
        'base_token','pool_base_token_reserves_after','pool_quote_token_reserves_after','virtual_quote_reserves']
    start=time.time()
    for day in sorted(tok.day.unique()):
        cp=tape_path(data,day,'pumpfun_all_swaps'); ap=tape_path(data,day,'pumpswap_all_swaps')
        c=pd.read_parquet(cp,columns=cc)
        a=pd.read_parquet(ap,columns=ac)
        f,e=tape_features(c,a)
        frames.append(f);edges.append(e)
        del c,a,f,e
        gc.collect()
        print('FEATURES',day,round(time.time()-start,1),flush=True)
    base=tok.merge(pd.concat(frames,ignore_index=True),on='mint',how='left',validate='one_to_one')
    base=base.merge(metadata_features(tok,data),on='mint',how='left',validate='one_to_one')
    edge=pd.concat(edges,ignore_index=True)
    edge=edge.loc[edge.mint.isin(tok.mint)].reset_index(drop=True)
    assert base.amm_n.notna().all(), 'Missing AMM data for listed token'
    if cache:
        cache=Path(cache);cache.mkdir(exist_ok=True,parents=True)
        base.to_parquet(cache/'base.parquet',index=False)
        edge.to_parquet(cache/'edges.parquet',index=False)
    return base,edge


def learned_wallet_scores(count, amount, amount2, held, sold, first, hit, returns,
                          graph_rows, graph_cols, prior, prior_return):
    """ssss reverse idea: behaviour + PPMI co-buy graph -> historical success.

    Fitted only on already resolved tokens, never on the predicted token's label.
    The target here is post-migration success, not the ssss teacher's behaviour.
    """
    active=np.flatnonzero(count>0)
    empty=np.zeros(len(count),dtype=np.float32)
    if len(active)<100:
        return np.full(len(count),prior[1]),np.full(len(count),prior_return),empty,empty
    n=count[active];den=np.maximum(n,1)
    x=np.column_stack([np.log1p(n),np.log1p(amount[active]/den),
        np.sqrt(np.maximum(amount2[active]/den-(amount[active]/den)**2,0)),
        held[active]/den,sold[active]/den,first[active]/den])
    vocab=np.flatnonzero(count>=3)
    mapping=np.full(len(count),-1,dtype=np.int32);mapping[vocab]=np.arange(len(vocab))
    # Float32 log/SVD kernels vary across CPU instruction sets. Quantise the
    # double-precision graph and embedding before tree fitting, not predictions.
    emb=np.zeros((len(active),16),dtype=np.float64)
    known=mapping[active]>=0
    if len(vocab)>20 and graph_rows:
        gr=mapping[np.concatenate(graph_rows)];gc_=mapping[np.concatenate(graph_cols)]
        valid=(gr>=0)&(gc_>=0)
        matrix=sp.coo_matrix((np.ones(int(valid.sum()),dtype=np.float64),(gr[valid],gc_[valid])),
                             shape=(len(vocab),len(vocab))).tocsr()
        matrix=matrix+matrix.T
        coo=matrix.tocoo();total=float(matrix.sum())
        rs=np.asarray(matrix.sum(axis=1)).ravel()
        cs=np.asarray(matrix.sum(axis=0)).ravel()**.75
        cs=cs/max(cs.sum(),1)*total
        pmi=np.round(np.log(np.maximum(coo.data*total,1e-9)/(rs[coo.row]*cs[coo.col]+1e-9)),10)
        positive=pmi>0
        graph=sp.csr_matrix((pmi[positive],(coo.row[positive],coo.col[positive])),shape=matrix.shape)
        dim=min(16,len(vocab)-1)
        if graph.nnz:
            with threadpool_limits(limits=4):
                z=np.round(TruncatedSVD(n_components=dim,n_iter=4,random_state=SEED).fit_transform(graph),6)
            emb[known,:dim]=z[mapping[active][known]]
    x=np.round(np.column_stack([x,known.astype(float),emb]),8)
    eligible=n>=8
    p5=np.full(len(count),prior[1]);ev=np.full(len(count),prior_return)
    if eligible.sum()>=80:
        for target,output in [((hit[active,1]+10*prior[1])/(n+10),p5),
                              ((returns[active]+10*prior_return)/(n+10),ev)]:
            model=lgb.LGBMRegressor(n_estimators=150,num_leaves=15,min_child_samples=50,
                learning_rate=.04,reg_lambda=10.,n_jobs=4,verbosity=-1,
                random_state=SEED,deterministic=True,force_col_wise=True)
            model.fit(x[eligible],target[eligible],sample_weight=np.sqrt(np.minimum(n[eligible],100)))
            output[active]=model.predict(x)
    else:
        p5[active]=(hit[active,1]+10*prior[1])/(n+10)
        ev[active]=(returns[active]+10*prior_return)/(n+10)
    graph_known=np.zeros(len(count));graph_known[vocab]=1.
    embedding_norm=np.zeros(len(count));embedding_norm[active]=np.linalg.norm(emb,axis=1)
    return p5,ev,graph_known,embedding_norm


def reputation(base, edges, ranking_path=None, learned=True, learn_archive=False):
    """Frozen daily ratings from resolved previous tokens, recomputed each run.

    No held-out day's labels enter any feature for that day. Test has no labels.
    Vocab codes are opaque keys only; future vocab membership affects no statistic.
    """
    base=base.sort_values(['mt','mint'],kind='stable').reset_index(drop=True).copy()
    edge=edges.copy()
    edge['wid'], names=pd.factorize(edge.wallet,sort=False)
    groups={m:(g.wid.to_numpy(),g.buy_sol.to_numpy(),g.holding.to_numpy(),
               g.sold.to_numpy(),g.first_ts.to_numpy()) for m,g in edge.groupby('mint',sort=False)}
    n=len(names); count=np.zeros(n);hits=np.zeros((n,3));returns=np.zeros(n)
    amount=np.zeros(n);amount2=np.zeros(n);held=np.zeros(n);sold=np.zeros(n);first=np.zeros(n)
    graph_rows=[];graph_cols=[]
    creator_stats={}; rows=[]; cursor=0; eligible=base.loc[base.max_x.notna()].sort_values(['mt','mint'])
    records=list(eligible[['mint','mt','max_x','final_x','creator']].itertuples(index=False,name=None))
    global_hits=np.zeros(3); global_n=0; global_return=0.
    for day, day_rows in base.groupby('day',sort=True):
        cutoff=pd.Timestamp(day,tz='UTC').timestamp()-GAP
        while cursor<len(records) and records[cursor][1]<=cutoff:
            mint,mt,mx,fx,creator=records[cursor]
            y=np.array([mx>=k for k in TARGETS],float)
            r=float(pnl([5.],[mx],[fx])[0])
            # Features cap historical extreme PnL, but evaluation never caps gains.
            clipped=min(r,20.)
            w=groups.get(mint)
            if w is not None:
                ids,b,h,s,ft=w
                count[ids]+=1;hits[ids]+=y;returns[ids]+=clipped
                amount[ids]+=b;amount2[ids]+=b*b;held[ids]+=h;sold[ids]+=s;first[ids]+=ft
                # First 40 buyers, neighbouring first-appearance positions, past tokens only.
                order=np.argsort(ft,kind='stable')[:40]; seq=ids[order];times=ft[order]
                for offset in (1,2,3,4):
                    if len(seq)>offset:
                        # Same-second buyers have no observed strict ordering.
                        keep=times[:-offset]<times[offset:]
                        graph_rows.append(seq[:-offset][keep]);graph_cols.append(seq[offset:][keep])
            cs=creator_stats.setdefault(creator,np.zeros(5))
            cs[0]+=1;cs[1:4]+=y;cs[4]+=clipped
            global_hits+=y;global_n+=1;global_return+=clipped;cursor+=1
        prior=(global_hits+1)/(global_n+20)
        prior_return=global_return/max(global_n,1)
        if learned and (learn_archive or (day_rows.split!='archive').any()):
            learned_p,learned_ev,graph_known,graph_norm=learned_wallet_scores(
                count,amount,amount2,held,sold,first,hits,returns,graph_rows,graph_cols,prior,prior_return)
            print('WALLET_STUDENT',day,'resolved',global_n,'wallets',int((count>0).sum()),flush=True)
        else:
            learned_p=np.full(n,prior[1]);learned_ev=np.full(n,prior_return)
            graph_known=np.zeros(n);graph_norm=np.zeros(n)
        for row in day_rows.itertuples(index=False):
            f={'mint':row.mint}
            cs=creator_stats.get(row.creator,np.zeros(5))
            f['creator_history_n']=cs[0]
            for j,k in enumerate(TARGETS):
                f[f'creator_p{int(k)}']=(cs[j+1]+10*prior[j])/(cs[0]+10)
            f['creator_pnl5']=(cs[4]+10*prior_return)/(cs[0]+10)
            w=groups.get(row.mint)
            if w is not None:
                ids,b,h,s,ft=w; cnt=count[ids]; known=cnt>=3
                rates=(hits[ids]+10*prior)/(cnt[:,None]+10)
                r=(returns[ids]+10*prior_return)/(cnt+10)
                f.update(w_known_n=int(known.sum()),w_known_share=float(known.mean()),
                         w_hist_n_mean=float(cnt.mean()),w_hist_n_max=float(cnt.max()),
                         w_known_buy_share=float(b[known].sum()/max(b.sum(),1e-9)))
                for j,k in enumerate(TARGETS):
                    v=rates[:,j]
                    f[f'w_p{int(k)}_mean']=float(v.mean())
                    f[f'w_p{int(k)}_max']=float(v.max())
                    f[f'w_p{int(k)}_top3']=float(np.sort(v)[-3:].mean())
                    f[f'w_p{int(k)}_weighted']=float(np.average(v,weights=b))
                    f[f'w_p{int(k)}_holding']=float(np.average(v,weights=b*h)) if (b*h).sum()>0 else prior[j]
                f['w_pnl5_mean']=float(r.mean());f['w_pnl5_top3']=float(np.sort(r)[-3:].mean())
                f['w_positive_buy_share']=float(b[(r>0)&known].sum()/max(b.sum(),1e-9))
                for label,values in [('buy_size',amount),('holding',held),('sold',sold),('first_ts',first)]:
                    f['w_hist_'+label]=float(np.mean(values[ids][known]/cnt[known])) if known.any() else np.nan
                if learned:
                    for label,values in [('p5',learned_p),('ev5',learned_ev)]:
                        v=values[ids]
                        f['learned_'+label+'_mean']=float(v.mean())
                        f['learned_'+label+'_max']=float(v.max())
                        f['learned_'+label+'_top3']=float(np.sort(v)[-3:].mean())
                        f['learned_'+label+'_weighted']=float(np.average(v,weights=b))
                        f['learned_'+label+'_holding']=float(np.average(v,weights=b*h)) if (b*h).sum()>0 else float(v.mean())
                    f['learned_graph_known']=float(graph_known[ids].mean())
                    f['learned_graph_norm']=float(np.average(graph_norm[ids],weights=b))
            rows.append(f)
    result=base.merge(pd.DataFrame(rows),on='mint',how='left',validate='one_to_one')
    if ranking_path:
        prior=(global_hits+1)/(global_n+20)
        ranking=pd.DataFrame({'wallet':names,'resolved_tokens':count.astype(int),
                              'p3':(hits[:,0]+10*prior[0])/(count+10),
                              'p5':(hits[:,1]+10*prior[1])/(count+10),
                              'p10':(hits[:,2]+10*prior[2])/(count+10),
                              'pnl5_smoothed':(returns+10*global_return/max(global_n,1))/(count+10)})
        ranking['as_of_day']=base.day.max()
        if learned:
            ranking['learned_p5']=learned_p
            ranking['learned_ev5']=learned_ev
        ranking.loc[ranking.resolved_tokens>0].sort_values('pnl5_smoothed',ascending=False).to_csv(ranking_path,index=False)
    return result


def feature_columns(df, family='full'):
    excluded={'mint','mt','day','split','max_x','final_x','creator'}
    if family=='wallet':
        simple={'age_s','amm_n','amm_sol','amm_buy_share','return60','drawdown60','buyer_holding_share','bundle_size','bundled_buys'}
        return [c for c in df if c.startswith(('w_','creator_')) or c in simple]
    return [c for c in df if c not in excluded and (family=='strong' or not c.startswith('learned_'))]


def classifier(params,seed=SEED):
    return lgb.LGBMClassifier(n_estimators=params.get('trees',300),learning_rate=.04,
        num_leaves=params.get('leaves',15),min_child_samples=params.get('min_child',100),
        reg_lambda=5.,colsample_bytree=.85,subsample=.9,subsample_freq=1,
        random_state=seed,n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)


def predict_heads(train,val,params):
    cols=feature_columns(train,params.get('family','full'))
    x=train[cols].astype(float).replace([np.inf,-np.inf],np.nan)
    v=val[cols].astype(float).replace([np.inf,-np.inf],np.nan)
    preds=[]; models=[]
    for k in TARGETS:
        y=train.max_x.ge(k).astype(int)
        if y.nunique()<2:
            preds.append(np.full(len(v),y.mean()));models.append(None)
        else:
            ensemble=[classifier(params,SEED+s).fit(x,y) for s in range(params.get('seeds',1))]
            preds.append(np.mean([m.predict_proba(v)[:,1] for m in ensemble],axis=0));models.append(ensemble[0])
    return np.column_stack(preds), models, cols


def decide(pred, thresholds, target=5.):
    index=TARGETS.index(float(target))
    return np.where(pred[:,index]>=thresholds[index],float(target),0.)


def fold_predictions(df,day,params):
    start=pd.Timestamp(day,tz='UTC').timestamp()
    tr=df.loc[(df.split=='train') & (df.mt<=start-GAP)].copy()
    val=df.loc[(df.split=='train') & (df.day==day)].copy()
    days=sorted(tr.day.unique());caldays=days[-5:]
    cal=tr.loc[tr.day.isin(caldays)]
    old=tr.loc[tr.mt<=pd.Timestamp(caldays[0],tz='UTC').timestamp()-GAP]
    cp,_,_=predict_heads(old,cal,params)
    vp,_,_=predict_heads(tr,val,params)
    return val,cp,vp


def tune_and_validate(df,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    days=sorted(df.loc[df.split=='train','day'].unique())
    devdays=days[-13:-7];holdout=days[-7:]
    configs=[dict(family=family,leaves=leaves,min_child=child,trees=350,seeds=2 if family=='strong' else 1)
             for family in ['wallet','full','strong'] for leaves,child in [(7,150),(15,100),(31,150)]]
    rows=[];start=time.time()
    for ci,cfg in enumerate(configs):
        for day in devdays:
            val,cp,vp=fold_predictions(df,day,cfg)
            for q in [.25,.5,1.,2.]:
                thr=np.quantile(cp,1-q/100,axis=0)
                for k in TARGETS:
                    tp=decide(vp,thr,k); scores=pnl(tp,val.max_x,val.final_x)
                    rows.append(dict(config=ci,day=day,q=q,target=k,pnl=float(scores.sum()),taken=int((tp>0).sum())))
        print('TUNING',ci,cfg,round(time.time()-start,1),flush=True)
    dev=pd.DataFrame(rows);dev.to_csv(out/'development_scores.csv',index=False)
    rank=dev.groupby(['config','q','target']).agg(pnl=('pnl','sum'),min_day=('pnl','min'),
        negative_days=('pnl',lambda s:int((s<0).sum())),positive_days=('pnl',lambda s:int((s>0).sum())),taken=('taken','sum')).reset_index()
    # Fixed objective chosen before holdout: penalise negative days and worst day.
    rank['objective']=rank.pnl + .5*rank.min_day - 2*rank.negative_days
    rank=rank.sort_values(['objective','pnl'],ascending=False)
    rank.to_csv(out/'development_selection.csv',index=False)
    best=rank.iloc[0]
    policy=dict(**configs[int(best.config)],q=float(best.q),target=float(best.target),
                dev_pnl=float(best.pnl),dev_days=list(devdays),holdout_days=list(holdout))
    (out/'policy.json').write_text(json.dumps(policy,indent=2))
    print('POLICY_FROZEN_BEFORE_HOLDOUT',policy,flush=True)
    wf=[]
    for day in holdout:
        val,cp,vp=fold_predictions(df,day,policy)
        for tag,q in [('selected',policy['q']),('conservative',policy['q']/2)]:
            thr=np.quantile(cp,1-q/100,axis=0)
            tp=decide(vp,thr,policy['target']);scores=pnl(tp,val.max_x,val.final_x)
            wf.append(dict(policy=tag,day=day,tokens=len(val),taken=int((tp>0).sum()),
                hits=int(((tp>0)&(val.max_x.to_numpy()>=tp)).sum()),pnl=float(scores.sum()),skip_all=0.))
        print('WALK_FORWARD',wf[-2],flush=True)
    wf=pd.DataFrame(wf);wf.to_csv(out/'walk_forward.csv',index=False)
    selected=wf.loc[wf.policy=='selected']
    # Fallback is evaluated and reported explicitly, never hidden in a new claim of untouched validation.
    if (selected.pnl<0).sum()>len(holdout)//2 or selected.pnl.sum()<=0:
        cons=wf.loc[wf.policy=='conservative']
        policy['fallback_evaluated']=True
        if cons.pnl.sum()>0 and (cons.pnl<0).sum()<=len(holdout)//2:
            policy['q']/=2;policy['chosen_validation']='conservative'
        else:
            policy['chosen_validation']='none_passed'
    else:
        policy['chosen_validation']='selected'
    (out/'policy.json').write_text(json.dumps(policy,indent=2))
    print(wf.to_string(index=False),flush=True)
    return policy,wf


def final_predict(df,policy,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    te=df.loc[df.split=='test'].copy()
    assert te.day.nunique()==1
    start=pd.Timestamp(te.day.iloc[0],tz='UTC').timestamp()
    tr=df.loc[(df.split=='train')&(df.mt<=start-GAP)].copy()
    days=sorted(tr.day.unique());caldays=days[-5:]
    cal=tr.loc[tr.day.isin(caldays)]
    old=tr.loc[tr.mt<=pd.Timestamp(caldays[0],tz='UTC').timestamp()-GAP]
    cp,_,_=predict_heads(old,cal,policy)
    thresholds=np.quantile(cp,1-policy['q']/100,axis=0)
    pred,models,cols=predict_heads(tr,te,policy)
    tp=decide(pred,thresholds,policy['target'])
    sub=pd.DataFrame({'mint':te.mint.to_numpy(),'tp':tp})
    assert not sub.mint.duplicated().any()
    assert (sub.tp.eq(0)|sub.tp.between(3,100)).all()
    sub.to_csv(out/'submission.csv',index=False)
    scores=pd.DataFrame(pred,columns=['p3','p5','p10']);scores.insert(0,'mint',te.mint.to_numpy());scores['tp']=tp
    scores.to_csv(out/'test_predictions.csv',index=False)
    imps=pd.DataFrame({'feature':cols,'importance':models[TARGETS.index(policy['target'])].feature_importances_})
    imps.sort_values('importance',ascending=False).to_csv(out/'feature_importance.csv',index=False)
    print('SUBMISSION',len(sub),'taken',int((tp>0).sum()),'thresholds',thresholds,flush=True)
    return sub


def run(data,cache,out,mode='all'):
    cache=Path(cache);out=Path(out);out.mkdir(exist_ok=True,parents=True)
    if mode=='features':
        base,edge=build_base(data,cache)
        df=reputation(base,edge,out/'wallet_ranking.csv')
        df.to_parquet(cache/'features.parquet',index=False)
    elif mode=='reputation':
        base=pd.read_parquet(cache/'base.parquet');edge=pd.read_parquet(cache/'edges.parquet')
        df=reputation(base,edge,out/'wallet_ranking.csv')
        df.to_parquet(cache/'features.parquet',index=False)
    elif mode=='train':
        df=pd.read_parquet(cache/'features.parquet')
        tune_and_validate(df,out)
    elif mode=='predict':
        df=pd.read_parquet(cache/'features.parquet')
        policy=json.loads((out/'policy.json').read_text())
        final_predict(df,policy,out)
    else:
        base,edge=build_base(data,cache)
        df=reputation(base,edge,out/'wallet_ranking.csv')
        policy,wf=tune_and_validate(df,out)
        if policy['chosen_validation']=='none_passed':
            raise RuntimeError('Neither candidate passed the validation gate; inspect reports before predicting test.')
        final_predict(df,policy,out)


# Source: scripts/recent_reputation.py
"""Causal recency-weighted wallet outcomes. No full-file frequencies or outcomes."""
import numpy as np
import pandas as pd


def recent_reputation(base,edges,half_life_days=7.):
    b=base.sort_values(['mt','mint'],kind='stable')
    edge=edges.copy();edge['wid'],names=pd.factorize(edge.wallet,sort=False)
    groups={m:(g.wid.to_numpy(),g.buy_sol.to_numpy(),g.holding.to_numpy())
            for m,g in edge.groupby('mint',sort=False)}
    n=len(names);count=np.zeros(n);hits=np.zeros((n,3));pay=np.zeros((n,3))
    records=list(b.loc[b.max_x.notna(),['mint','mt','max_x','final_x']].itertuples(index=False,name=None))
    global_n=0.;global_hits=np.zeros(3);global_pay=np.zeros(3);cursor=0;previous=None;rows=[]
    for day,query in b.groupby('day',sort=True):
        cutoff=pd.Timestamp(day,tz='UTC').timestamp()-GAP
        if previous is not None:
            factor=2**(-(cutoff-previous)/(half_life_days*86400))
            count*=factor;hits*=factor;pay*=factor
            global_n*=factor;global_hits*=factor;global_pay*=factor
        while cursor<len(records) and records[cursor][1]<=cutoff:
            mint,mt,mx,fx=records[cursor]
            decay=2**(-(cutoff-mt)/(half_life_days*86400))
            y=np.array([mx>=k for k in [3.,5.,10.]],float)
            r=np.array([pnl([k],[mx],[fx])[0] for k in [3.,5.,10.]])
            r=np.minimum(r,[1.7,3.7,8.7])
            w=groups.get(mint)
            if w is not None:
                ids,_,_=w;count[ids]+=decay;hits[ids]+=decay*y;pay[ids]+=decay*r
            global_n+=decay;global_hits+=decay*y;global_pay+=decay*r;cursor+=1
        pri=(global_hits+1)/(global_n+20);pri_pay=global_pay/max(global_n,1)
        for row in query.itertuples(index=False):
            f={'mint':row.mint};w=groups.get(row.mint)
            if w is not None:
                ids,vol,holding=w;nw=count[ids];known=nw>=2
                post=(hits[ids]+5*pri)/(nw[:,None]+5)
                ev=(pay[ids]+5*pri_pay)/(nw[:,None]+5)
                f['recent_known_share']=float(known.mean())
                f['recent_known_volume']=float(vol[known].sum()/max(vol.sum(),1e-9))
                f['recent_effective_n']=float(np.log1p(np.minimum(nw,100)).mean())
                for j,k in enumerate([3,5,10]):
                    v=post[:,j];r=ev[:,j]
                    f[f'recent_p{k}_mean']=float(v.mean())
                    f[f'recent_p{k}_top3']=float(np.sort(v)[-3:].mean())
                    f[f'recent_p{k}_volume']=float(np.average(v,weights=vol))
                    f[f'recent_uplift{k}']=float(np.average(v,weights=vol)/max(pri[j],1e-6))
                    f[f'recent_pnl{k}_mean']=float(r.mean())
                    f[f'recent_pnl{k}_top3']=float(np.sort(r)[-3:].mean())
                    f[f'recent_positive{k}_volume']=float(vol[(r>0)&known].sum()/max(vol.sum(),1e-9))
                    f[f'recent_p{k}_held']=float(np.average(v,weights=vol*holding)) if (vol*holding).sum()>0 else pri[j]
            rows.append(f)
        previous=cutoff
    return pd.DataFrame(rows)
# Source: scripts/model_v2.py
"""Matched-model calibration, rolling training and PnL-aware per-token decisions."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression

LEVELS=np.array([3.,5.,10.])
CONFIGS=[
    dict(name='compact_class',family='compact',task='class',leaves=15,child=150,trees=350),
    dict(name='full_class15',family='full',task='class',leaves=15,child=150,trees=350),
    dict(name='full_class31',family='full',task='class',leaves=31,child=150,trees=350),
    dict(name='full_payoff15',family='full',task='payoff',leaves=15,child=150,trees=350),
    dict(name='full_payoff31',family='full',task='payoff',leaves=31,child=150,trees=350),
]


def columns(df,family):
    forbidden={'mint','mt','day','split','max_x','final_x','creator','creator_history_n',
               'w_hist_n_mean','w_hist_n_max','w_known_n','learned_graph_norm'}
    allcols=[c for c in df if c not in forbidden]
    if family=='compact':
        core={'age_s','dev_balance','bundle_size','bundled_buys','bundled_buys_count',
              'amm_n','amm_sol','amm_wallets','amm_buy_share','amm_net_sol','return60','runup60',
              'drawdown60','buy_max','sell_max','depth_last','depth_change','volume_depth',
              'wallet_top1','wallet_hhi','buyer_sold_share','buyer_holding_share','held_buy_volume_share',
              'curve_n','curve_sol','curve_wallets','curve_duration','migration_pop','curve_top1',
              'w30_buyshare','w45_buyshare','w30_return','w45_return','late_over_early',
              'learned_ev5_mean','learned_ev5_top3','learned_p5_weighted'}
        return [c for c in allcols if c in core or c.startswith('recent_')]
    return allcols


def fit_scores(old,query,cfg,seed=42):
    cols=columns(old,cfg['family'])
    x=old[cols].astype(float).replace([np.inf,-np.inf],np.nan)
    xv=query[cols].astype(float).replace([np.inf,-np.inf],np.nan)
    weights=2**(-(old.mt.max()-old.mt.to_numpy())/(14*86400))
    kw=dict(n_estimators=cfg['trees'],learning_rate=.035,num_leaves=cfg['leaves'],
            min_child_samples=cfg['child'],reg_lambda=10.,colsample_bytree=.8,
            subsample=.85,subsample_freq=1,n_jobs=4,verbosity=-1,random_state=seed,
            deterministic=True,force_col_wise=True)
    preds=[]
    for level in LEVELS:
        if cfg.get('engine')=='catboost':
            from catboost import CatBoostClassifier,CatBoostRegressor
            catkw=dict(iterations=cfg['trees'],depth=cfg['depth'],learning_rate=.04,
                l2_leaf_reg=20.,thread_count=4,random_seed=seed,verbose=False,
                allow_writing_files=False,bootstrap_type='Bernoulli',subsample=.8)
            if cfg['task']=='class':
                y=(old.max_x.to_numpy()>=level).astype(int)
                model=CatBoostClassifier(**catkw).fit(x,y,sample_weight=weights)
                p=model.predict_proba(xv)[:,1]
            else:
                y=np.minimum(pnl(np.full(len(old),level),old.max_x,old.final_x),level-1.3)
                model=CatBoostRegressor(**catkw).fit(x,y,sample_weight=weights)
                p=model.predict(xv)
            preds.append(p)
            continue
        if cfg['task']=='class':
            y=(old.max_x.to_numpy()>=level).astype(int)
            model=lgb.LGBMClassifier(**kw).fit(x,y,sample_weight=weights)
            p=model.predict_proba(xv)[:,1]
        else:
            # Robust training cap only; all reported evaluation PnL remains exact.
            y=np.minimum(pnl(np.full(len(old),level),old.max_x,old.final_x),level-1.3)
            model=lgb.LGBMRegressor(**kw).fit(x,y,sample_weight=weights)
            p=model.predict(xv)
        preds.append(p)
    return np.column_stack(preds)


def split_day(df,day):
    start=pd.Timestamp(day,tz='UTC').timestamp()
    known=df.loc[df.max_x.notna() & (df.mt<=start-GAP) & (df.mt>=start-30*86400)].copy()
    cal_start=start-5*86400
    old=known.loc[known.mt<=cal_start-GAP]
    cal=known.loc[known.mt>=cal_start]
    val=df.loc[df.day.eq(day)].copy()
    assert len(old)>3000 and len(cal)>500
    assert old.mt.max()+3660<cal_start
    assert cal.mt.max()+3660<start
    return old,cal,val


def fold_scores(df,day,cfg,seeds=(42,)):
    old,cal,val=split_day(df,day)
    joined=pd.concat([cal,val],ignore_index=True)
    scores=np.mean([fit_scores(old,joined,cfg,seed) for seed in seeds],axis=0)
    # The model is deliberately NOT refitted after calibration.
    return cal,val,scores[:len(cal)],scores[len(cal):]


def calibrated_ev(cal,cp,vp,z=0.):
    """Monotone payoff calibration on past rows; fixed bins, shrinkage and uncertainty.

    No statistics of the validation/test batch affect a decision.
    """
    ev=np.empty_like(vp)
    quantiles=[0,.5,.75,.9,.95,.98,1.]
    for j,level in enumerate(LEVELS):
        score=cp[:,j]
        # Conservative calibration cap, not an alteration of the evaluation metric.
        pay=np.minimum(pnl(np.full(len(cal),level),cal.max_x,cal.final_x),level-1.3)
        cuts=np.unique(np.quantile(score,quantiles))
        groups=np.searchsorted(cuts[1:-1],score,side='right')
        xs=[];ys=[];ws=[]
        for group in np.unique(groups):
            m=groups==group;n=int(m.sum());y=pay[m]
            # Shrink sparse tails to the day's unconditional payoff; avoid optimistic maxima.
            avg=(y.sum()+10*pay.mean())/(n+10)
            uncertainty=np.std(y,ddof=1)/np.sqrt(n) if n>1 else level
            xs.append(float(np.mean(score[m])));ys.append(float(avg-z*uncertainty));ws.append(n)
        if len(xs)<2:
            ev[:,j]=float(np.mean(ys))
        else:
            ir=IsotonicRegression(increasing=True,out_of_bounds='clip').fit(xs,ys,sample_weight=ws)
            ev[:,j]=ir.predict(vp[:,j])
    return ev


def policy_decision(cal,cp,vp,policy):
    """A rank or calibrated score never bypasses resolved-payoff admission.

    All thresholds, cohorts and priors use the historical calibration set only.
    Query rows never affect one another. Research reports predating this guard
    retain their original rank-only meaning; new selection and delivery use it.
    """
    cp=np.asarray(cp,dtype=float);vp=np.asarray(vp,dtype=float)
    if cp.shape!=(len(cal),len(LEVELS)) or vp.ndim!=2 or vp.shape[1]!=len(LEVELS):
        raise ValueError('Calibration/query scores must have three aligned heads')
    kind=policy['kind']
    if kind not in ['quantile','quantile_ev','ev']:
        raise ValueError('Unknown policy kind: '+str(kind))
    raw=np.zeros(len(vp));cohorts={};thresholds={}
    valid_query=np.isfinite(vp).all(axis=1)
    valid_cal=(len(cal)>0 and np.isfinite(cp).all()
               and np.isfinite(cal[['max_x','final_x']].to_numpy(float)).all())
    if not valid_cal:
        return raw,[dict(reason='invalid_calibration',allowed=False,taken=0)]
    if kind.startswith('quantile'):
        target=float(policy['target']);j=list(LEVELS).index(target)
        if not 0<float(policy['q'])<=100:raise ValueError('Invalid tail quantile')
        threshold=float(np.quantile(cp[:,j],1-policy['q']/100))
        raw=np.where(valid_query & (vp[:,j]>=threshold),target,0.)
        cohorts[target]=cp[:,j]>=threshold;thresholds[target]=threshold
    else:
        cal_ev=calibrated_ev(cal,cp,cp,policy['z'])
        index=cal_ev.argmax(axis=1)
        cal_tp=np.where(cal_ev[np.arange(len(cal)),index]>policy['margin'],LEVELS[index],0.)
        if valid_query.any():
            ev=calibrated_ev(cal,cp,vp[valid_query],policy['z'])
            index=ev.argmax(axis=1)
            raw[valid_query]=np.where(ev[np.arange(len(ev)),index]>policy['margin'],LEVELS[index],0.)
        cohorts={float(level):cal_tp==level for level in LEVELS}
    audit=[];result=raw.copy()
    for target,tail in cohorts.items():
        exact=pnl(np.full(len(cal),target),cal.max_x,cal.final_x)
        capped=np.minimum(exact,target-1.3)
        n=int(tail.sum());total=float(exact[tail].sum())
        expected=float((capped[tail].sum()+10*capped.mean())/(n+10))
        reason=('insufficient_calibration' if n<20 else
                'nonpositive_realized_pnl' if total<=0 else
                'nonpositive_shrunk_ev' if expected<=0 else 'allowed')
        allowed=reason=='allowed'
        candidates=int((raw==target).sum())
        if not allowed:result[result==target]=0.
        audit.append(dict(target=target,threshold=thresholds.get(target),
            calibration_count=n,calibration_pnl=total,shrunk_ev=expected,
            minimum_calibration_count=20,prior_weight=10,allowed=allowed,
            reason=reason,candidates=candidates,taken=int((result==target).sum())))
    return result,audit


def decide_policy(cal,cp,vp,policy):
    return policy_decision(cal,cp,vp,policy)[0]


def policies():
    return ([dict(kind='quantile',q=q,target=float(k)) for q in [.5,1.,2.,5.,10.] for k in LEVELS]
            +[dict(kind='ev',z=z,margin=m) for z in [0.,.5,1.] for m in [0.,.15]])


def generate_scores(df,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    days=sorted(df.loc[df.split.eq('train'),'day'].unique())
    for cfg in CONFIGS:
        for day in days:
            path=out/f"{cfg['name']}_{day}.npz"
            if path.exists():continue
            cal,val,cp,vp=fold_scores(df,day,cfg)
            np.savez_compressed(path,cp=cp,vp=vp,
                cal_mint=cal.mint.to_numpy(dtype=str),val_mint=val.mint.to_numpy(dtype=str))
            print('SCORES',cfg['name'],day,flush=True)


def evaluate_and_select(df,score_dir,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);score_dir=Path(score_dir)
    days=sorted(df.loc[df.split.eq('train'),'day'].unique())
    development=days[:-7];validation=days[-7:]
    ps=policies();rows=[]
    # Select using only the first 23 days. Last seven are evaluated after the selection is written.
    for ci,cfg in enumerate(CONFIGS):
        for day in development:
            _,cal,val=split_day(df,day)
            f=np.load(score_dir/f"{cfg['name']}_{day}.npz")
            assert np.array_equal(f['cal_mint'],cal.mint) and np.array_equal(f['val_mint'],val.mint)
            for pi,policy in enumerate(ps):
                tp=decide_policy(cal,f['cp'],f['vp'],policy)
                daily=pnl(tp,val.max_x,val.final_x)
                rows.append(dict(config=ci,policy=pi,day=day,taken=int((tp>0).sum()),
                    hits=int(((tp>0)&(val.max_x.to_numpy()>=tp)).sum()),pnl=float(daily.sum())))
    dev=pd.DataFrame(rows);dev.to_csv(out/'development_daily.csv',index=False)
    g=dev.groupby(['config','policy'])
    rank=g.agg(pnl=('pnl','sum'),taken=('taken','sum'),best=('pnl','max'),worst=('pnl','min'),
        positive_days=('pnl',lambda x:int((x>0).sum())),negative_days=('pnl',lambda x:int((x<0).sum())),
        active_days=('taken',lambda x:int((x>0).sum()))).reset_index()
    rank['without_best_day']=rank.pnl-rank.best
    rank['eligible']=(rank.taken>=50)&(rank.active_days>=10)&(rank.without_best_day>0)
    rank['objective']=rank.without_best_day+.5*rank.worst
    rank=rank.sort_values(['eligible','objective'],ascending=False)
    rank.to_csv(out/'development_ranking.csv',index=False)
    best=rank.iloc[0]
    selection={'config':CONFIGS[int(best.config)],'policy':ps[int(best.policy)],
        'development_days':development,'validation_days':validation,
        'development_eligible':bool(best.eligible),'development_pnl':float(best.pnl),
        'development_takes':int(best.taken),'without_best_day':float(best.without_best_day),
        'adaptive_validation':True,'seeds':[42]}
    (out/'selection_before_validation.json').write_text(json.dumps(selection,indent=2))
    print('SELECTION',selection,flush=True)
    cfg=selection['config'];rows=[]
    for day in validation:
        _,cal,val=split_day(df,day)
        f=np.load(score_dir/f"{cfg['name']}_{day}.npz")
        tp=decide_policy(cal,f['cp'],f['vp'],selection['policy'])
        rows.append(dict(day=day,tokens=len(val),taken=int((tp>0).sum()),
            hits=int(((tp>0)&(val.max_x.to_numpy()>=tp)).sum()),pnl=float(pnl(tp,val.max_x,val.final_x).sum()),skip_all=0.))
    wf=pd.DataFrame(rows);wf.to_csv(out/'walk_forward.csv',index=False)
    selection.update(validation_pnl=float(wf.pnl.sum()),validation_takes=int(wf.taken.sum()),
                     validation_negative_days=int(wf.pnl.lt(0).sum()),validation_positive_days=int(wf.pnl.gt(0).sum()))
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    print(wf.to_string(index=False),flush=True)
    print('V2_RESULT',selection,flush=True)
    return selection


# Source: scripts/rich_features.py
"""Snapshot-only tape, participant, launch and URL features, read one day at a time."""
from pathlib import Path
from urllib.parse import urlparse,unquote
import re,json,gc,time
import numpy as np
import pandas as pd

SNOWFLAKE_EPOCH=1288834974657
MICRO_COLUMNS=['buy_sol','sell_sol','n_buy','n_sell','wallets','return','range','depth_change','mean_size','max_size','fee_sol','payer_diff']
PARTICIPANT_COLUMNS=['buy_sol','sell_sol','buy_tok','sell_tok','first_buy','first_sell','first_event','last_event','n_buy','n_sell','curve_buy_sol','curve_sell_sol','curve_net_tok','curve_net_sol','amm_net_tok','observed_balance','hold_value','bought','sold','curve_holder','retained','roundtrip','old_holder_sell','payer_self']

def tweet_from_url(value,snapshot):
    """No requests. A handle in a URL is a hint, never verified authorship."""
    u=urlparse(unquote(str(value or '')));host=(u.hostname or '').lower().removeprefix('www.')
    f={'tweet_present':0.,'tweet_age_seconds':np.nan,'tweet_hour_sin':np.nan,'tweet_hour_cos':np.nan,
       'tweet_weekday':np.nan,'tweet_handle_length':np.nan,'tweet_handle_digits':np.nan,'tweet_future':0.}
    if host not in {'twitter.com','x.com','mobile.twitter.com'}:return f
    m=re.search(r'/(?:[^/]+/status|i/web/status)/(\d{15,20})(?:/|$)',u.path)
    if not m:return f
    ts=((int(m.group(1))>>22)+SNOWFLAKE_EPOCH)/1000
    if ts>snapshot:
        f['tweet_future']=1.;return f
    hour=(ts%86400)/3600;handle=u.path.split('/')[1]
    f.update(tweet_present=1.,tweet_age_seconds=snapshot-ts,tweet_hour_sin=np.sin(hour*np.pi/12),
             tweet_hour_cos=np.cos(hour*np.pi/12),tweet_weekday=float(pd.Timestamp(ts,unit='s',tz='UTC').weekday()))
    if handle!='i':f.update(tweet_handle_length=float(len(handle)),tweet_handle_digits=float(sum(c.isdigit() for c in handle)))
    return f

def launch_features(tokens,data):
    meta=pd.read_csv(Path(data)/'pumpfun_token_creation.csv').set_index('mint')
    rows=[];texts=[];audit={'tokens':len(tokens),'direct_tweet_urls':0,'external_requests':0}
    for r in tokens.itertuples(index=False):
        m=meta.loc[r.mint];name=str(m['name']) if pd.notna(m['name']) else '';symbol=str(m['symbol']) if pd.notna(m['symbol']) else ''
        url=str(m.url) if pd.notna(m.url) else '';u=urlparse(url);host=(u.hostname or '').lower();text=(name+' '+symbol).encode('utf-8')[:96]
        textids=np.zeros(96,dtype=np.int16);textids[:len(text)]=np.frombuffer(text,dtype=np.uint8).astype(np.int16)+1;texts.append(textids)
        f={'mint':r.mint};f.update(tweet_from_url(url,r.mt+60));audit['direct_tweet_urls']+=int(f['tweet_present'])
        for tag,s in [('name',name),('symbol',symbol),('urlpath',u.path)]:
            f[tag+'_bytes']=len(s.encode('utf-8'));f[tag+'_spaces']=sum(c.isspace() for c in s)
            f[tag+'_punct']=sum(not c.isalnum() and not c.isspace() for c in s)
            f[tag+'_unique_ratio']=len(set(s))/max(len(s),1)
            f[tag+'_max_repeat']=max([len(x.group(0)) for x in re.finditer(r'(.)\1*',s)] or [0])
        for tag in ['ipfs','pinata','j7tracker','uxento','rapidlaunch','r2.dev','paid','launch']:
            f['uri_'+tag.replace('.','_')]=float(tag in host or ('ipfs'==tag and '/ipfs/' in u.path))
        f['uri_path_parts']=len([p for p in u.path.split('/') if p]);f['uri_query_length']=len(u.query)
        f['uri_cid_v0']=float(bool(re.search(r'/Qm[1-9A-HJ-NP-Za-km-z]{44}',u.path)))
        f['uri_cid_v1']=float('bafy' in u.path or 'bafk' in u.path)
        for col in ['mayhem_mode','tx_idx','is_cashback_enabled','direct_pf_invocation']:
            f['launch_'+col]=pd.to_numeric(m.get(col),errors='coerce')
        for tag,ts in [('creation',m.created_ts),('migration',r.mt)]:
            f[tag+'_hour_sin']=np.sin((ts%86400)/86400*2*np.pi);f[tag+'_hour_cos']=np.cos((ts%86400)/86400*2*np.pi)
            f[tag+'_weekday']=pd.Timestamp(ts,unit='s',tz='UTC').weekday()
        bundle=str(m.get('bundle_structure',''))
        for code in ['ATA','T:','B:','B2:','GP:','GL:']:
            f['bundle_'+code.replace(':','')+'_count']=bundle.count(code)
        transfers=re.findall(r'\b\d*T:([^: ]+):(\d+)',bundle)
        f['bundle_transfer_receivers']=len({x[0] for x in transfers});f['bundle_transfer_lamports']=sum(int(x[1]) for x in transfers)
        f['curve_lookback_censored']=float(r.mt-m.created_ts>30*86400)
        rows.append(f)
    return pd.DataFrame(rows),np.stack(texts),audit

def day_features(c,a):
    c=c.loc[c.failed.eq(0)&c.ts_rel.le(60)].copy();a=a.loc[a.ts_rel.between(0,60)].copy()
    a['wallet']=a.signing_wallet
    for d in [c,a]:
        d['buy']=d.direction.astype(str).str.upper().str.startswith('B')
        for k in ['sol','tok']:
            d['buy_'+k]=d[k].where(d.buy,0.);d['sell_'+k]=d[k].where(~d.buy,0.)
        d['buy_time']=d.ts_rel.where(d.buy);d['sell_time']=d.ts_rel.where(~d.buy)
    g=a.groupby(['mint','wallet'],sort=True)
    e=g.agg(buy_sol=('buy_sol','sum'),sell_sol=('sell_sol','sum'),buy_tok=('buy_tok','sum'),sell_tok=('sell_tok','sum'),
            first_buy=('buy_time','min'),first_sell=('sell_time','min'),first_event=('ts_rel','min'),last_event=('ts_rel','max'),n_buy=('buy','sum'),n_total=('buy','size'))
    e['n_sell']=e.n_total-e.n_buy;e=e.drop(columns='n_total')
    e['payer_self']=a.wallet.eq(a.fee_payer).groupby([a.mint,a.wallet],sort=True).mean()
    cp=c.loc[c.ts_rel.le(0)]
    ce=cp.groupby(['mint','wallet'],sort=True).agg(curve_buy_sol=('buy_sol','sum'),curve_sell_sol=('sell_sol','sum'),cb=('buy_tok','sum'),cs=('sell_tok','sum'))
    ce['curve_net_tok']=ce.cb-ce.cs;ce['curve_net_sol']=ce.curve_buy_sol-ce.curve_sell_sol
    # Keep all AMM actors and top observed curve holders, per token, at its snapshot.
    extra=ce.loc[~ce.index.isin(e.index)].reset_index().sort_values(['mint','curve_net_tok','wallet'],ascending=[True,False,True]).groupby('mint',sort=False).head(64).set_index(['mint','wallet']).index
    e=e.reindex(e.index.union(extra)).join(ce.drop(columns=['cb','cs']),how='left')
    times=['first_buy','first_sell','first_event','last_event'];e[times]=e[times].fillna(61.)
    e=e.fillna(0.);e['amm_net_tok']=e.buy_tok-e.sell_tok
    e['observed_balance']=(e.curve_net_tok+e.amm_net_tok).clip(lower=0)
    price=a.groupby('mint',sort=False).new_price.last()/1000 # raw reserve ratio -> SOL/token
    e['hold_value']=e.observed_balance*e.index.get_level_values('mint').map(price)
    e['bought']=e.buy_sol.gt(0).astype(float);e['sold']=e.sell_sol.gt(0).astype(float)
    e['curve_holder']=e.curve_net_tok.gt(0).astype(float);e['retained']=e.observed_balance.gt(0).astype(float)
    e['roundtrip']=(e.bought.eq(1)&e.sold.eq(1)&e.amm_net_tok.le(0)).astype(float)
    e['old_holder_sell']=(e.curve_holder.eq(1)&e.sold.eq(1)).astype(float)
    a['bin']=np.minimum((a.ts_rel/5).astype(int),11)
    a['depth']=(a.pool_quote_token_reserves_after.astype(float)+a.virtual_quote_reserves.astype(float))/1e9
    a['fee_sol']=pd.to_numeric(a.fee,errors='coerce').fillna(0)/1e9
    a['payer_diff']=a.wallet.ne(a.fee_payer).astype(float)
    rows=[];micro=[];mints=[]
    for mint,tape in a.groupby('mint',sort=True):
        w=e.loc[mint];f={'mint':mint};total=tape.sol.sum();buyers=w.bought.eq(1);sellers=w.sold.eq(1);holders=w.curve_holder.eq(1)
        for tag,values in [('buy',w.buy_sol),('sell',w.sell_sol),('held',w.hold_value),('curve',w.curve_buy_sol)]:
            v=values.to_numpy();s=v.sum();weights=v/max(s,1e-12);positive=v>0
            f[tag+'_wallet_count']=int(positive.sum());f[tag+'_hhi']=float((weights**2).sum())
            f[tag+'_entropy']=float(-(weights[positive]*np.log(weights[positive])).sum())
            for k in [1,3,5,10]:f[tag+'_top'+str(k)+'_share']=float(np.sort(v)[-k:].sum()/max(s,1e-12))
        for tag,mask in [('old',holders),('new',~holders),('retained',w.retained.eq(1)),('roundtrip',w.roundtrip.eq(1)),('old_seller',w.old_holder_sell.eq(1))]:
            f[tag+'_participant_share']=float(mask.mean());f[tag+'_buy_share']=float(w.loc[mask,'buy_sol'].sum()/max(w.buy_sol.sum(),1e-12))
            f[tag+'_sell_share']=float(w.loc[mask,'sell_sol'].sum()/max(w.sell_sol.sum(),1e-12));f[tag+'_hold_share']=float(w.loc[mask,'hold_value'].sum()/max(w.hold_value.sum(),1e-12))
        for tag,mask in [('buyer',buyers),('seller',sellers)]:
            for col in ['first_event','last_event','n_buy','n_sell','buy_sol','sell_sol','hold_value']:
                v=w.loc[mask,col].to_numpy()
                for q in [.25,.5,.75,.9]:f[tag+'_'+col+'_q'+str(int(q*100))]=float(np.quantile(v,q)) if len(v) else np.nan
        f['sell_only_share']=float((sellers&~buyers).mean());f['buy_after_sell_share']=float((w.first_sell<w.first_buy).mean())
        f['observed_negative_balance_share']=float((w.curve_net_tok+w.amm_net_tok<0).mean())
        fees=tape.groupby('fee_payer').sol.sum();f['fee_payer_wallet_ratio']=len(fees)/max(len(w),1);f['payer_top_share']=fees.max()/max(total,1e-12)
        f['same_payer_fraction']=float(tape.fee_payer.value_counts().iloc[0]/len(tape))
        f['slot_max_share']=tape.groupby('slot').sol.sum().max()/max(total,1e-12)
        f['same_second_max_share']=tape.groupby('ts_rel').sol.sum().max()/max(total,1e-12)
        f['duplicate_amount_share']=float(tape.sol.round(4).duplicated(keep=False).mean())
        f['tiny_trade_share']=float(tape.sol.lt(.01).mean());f['large_trade_share']=float(tape.sol.ge(5).mean())
        f['fee_to_volume']=tape.fee_sol.sum()/max(total,1e-12)
        for col in ['provided_gas_fee','provided_gas_limit','consumed_gas','lp_fee_basis_points','coin_creator_fees_basis_points','cash_back_fees_basis_points','virtual_quote_reserves']:
            x=pd.to_numeric(tape[col],errors='coerce');f[col+'_median']=x.median();f[col+'_spread']=x.quantile(.9)-x.quantile(.1)
        f['program_count']=tape.parent_program.nunique();f['program_top_share']=tape.parent_program.fillna('').value_counts().iloc[0]/len(tape)
        sequence=np.zeros((12,len(MICRO_COLUMNS)),dtype=np.float32)
        for bi,d in tape.groupby('bin',sort=True):
            p=d.new_price.to_numpy();dep=d.depth.to_numpy()
            sequence[bi]=[d.buy_sol.sum(),d.sell_sol.sum(),d.buy.sum(),(~d.buy).sum(),d.wallet.nunique(),
                          p[-1]/p[0]-1,p.max()/p.min()-1,dep[-1]/max(dep[0],1e-9)-1,d.sol.mean(),d.sol.max(),d.fee_sol.sum(),d.payer_diff.mean()]
        for j,col in enumerate(MICRO_COLUMNS):
            v=sequence[:,j];f['micro_'+col+'_std']=float(v.std());f['micro_'+col+'_trend']=float(np.dot(v,np.arange(12)-5.5)/143)
            f['micro_'+col+'_last_first']=float(v[6:].sum()-v[:6].sum())
        rows.append(f);micro.append(sequence);mints.append(mint)
    return pd.DataFrame(rows),e.reset_index(),np.array(mints),np.stack(micro)

def build_rich(data,out):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True);tok=read_tokens(data);start=time.time()
    cc=['mint','failed','ts_rel','sol','tok','direction','wallet']
    ac=['mint','ts_rel','sol','tok','direction','signing_wallet','fee_payer','new_price','slot','fee','provided_gas_fee','provided_gas_limit','consumed_gas','lp_fee_basis_points','coin_creator_fees_basis_points','cash_back_fees_basis_points','virtual_quote_reserves','pool_quote_token_reserves_after','parent_program']
    frames=[];parts=[];seqs=[];ids=[]
    for day in sorted(tok.day.unique()):
        c=pd.read_parquet(tape_path(data,day,'pumpfun_all_swaps'),columns=cc)
        a=pd.read_parquet(tape_path(data,day,'pumpswap_all_swaps'),columns=ac)
        f,p,m,s=day_features(c,a);frames.append(f);parts.append(p);seqs.append(s);ids.append(m)
        del c,a;gc.collect();print('RICH_DAY',day,round(time.time()-start,1),flush=True)
    f=pd.concat(frames,ignore_index=True);p=pd.concat(parts,ignore_index=True);p=p.loc[p.mint.isin(tok.mint)]
    launch,text,audit=launch_features(tok,data);f=tok[['mint']].merge(f,on='mint',validate='one_to_one').merge(launch,on='mint',validate='one_to_one')
    sequence=np.concatenate(seqs);mint=np.concatenate(ids);index=pd.Index(mint).get_indexer(tok.mint);assert (index>=0).all()
    f.to_parquet(out/'own_features.parquet',index=False);p.to_parquet(out/'participants.parquet',index=False)
    np.savez_compressed(out/'sequences.npz',mint=tok.mint.to_numpy(dtype=str),micro=sequence[index],text=text)
    (out/'social_audit.json').write_text(json.dumps(audit,indent=2));(out/'feature_catalog.json').write_text(json.dumps({'own_features':list(f.columns),'micro':MICRO_COLUMNS,'participant':PARTICIPANT_COLUMNS},indent=2))

# Source: scripts/rich_history.py
"""Causal daily wallet histories for buyers, sellers and observed curve holders."""
from pathlib import Path
import gc,json,time
import numpy as np
import pandas as pd

HISTORY_COLUMNS=['log_n','known','age_days','idle_days','p3','p5','p10','ev3','ev5','ev10',
 'short_log_n','short_p3','short_p5','short_p10','short_ev3','long_log_n','long_p3','long_p5','long_p10','long_ev3',
 'buy_rate','sell_rate','held_rate','curve_rate','roundtrip_rate','mean_log_buy','mean_log_sell','mean_first_buy',
 'held_p3','exit_p3','recent_excess3','p3_trend']

def canonical_history_features(frame):
    """Remove platform-dependent posterior cancellation noise before fitting.

    In particular, an unseen wallet's posterior minus its prior is mathematically
    zero, but raw floating arithmetic can produce +/-1e-17. Trees can split on
    that sign. Bounded history statistics use a fixed eight-decimal representation.
    """
    cols=[c for c in frame if c.startswith('hist_')]
    result=frame.copy()
    values=np.round(result[cols].to_numpy(dtype=np.float64),8)
    values[values==0.]=0.  # Canonical positive zero, including rounded -0.0.
    result[cols]=values
    return result

def build_history(tokens,participants):
    tok=tokens.sort_values(['mt','mint']).reset_index(drop=True)
    p=participants.sort_values(['mint','wallet']).reset_index(drop=True)
    wid,names=pd.factorize(p.wallet,sort=True);groups=p.groupby('mint',sort=False).indices
    own=p[PARTICIPANT_COLUMNS].to_numpy(np.float32);del p;gc.collect()
    col={n:i for i,n in enumerate(PARTICIPANT_COLUMNS)};n=len(names)
    count=np.zeros(n);hit=np.zeros((n,3));pay=np.zeros((n,3));behavior=np.zeros((n,8))
    held_hit=np.zeros(n);exit_hit=np.zeros(n);first=np.full(n,np.inf);last=np.zeros(n)
    dc=np.zeros((2,n));dh=np.zeros((2,n,3));dp=np.zeros((2,n,3))
    global_n=0.;global_h=np.zeros(3);global_p=np.zeros(3);dec_global_n=np.zeros(2);dec_global_h=np.zeros((2,3))
    records=list(tok.loc[tok.max_x.notna(),['mint','mt','max_x','final_x']].itertuples(index=False,name=None))
    cursor=0;previous=None;rows=[];wallet_seq=np.zeros((len(tok),32,len(PARTICIPANT_COLUMNS)+len(HISTORY_COLUMNS)),dtype=np.float32);mask=np.zeros((len(tok),32),bool)
    for day,query in tok.groupby('day',sort=True):
        cutoff=pd.Timestamp(day,tz='UTC').timestamp()-GAP
        if previous is not None:
            factors=2**(-(cutoff-previous)/(86400*np.array([3.,14.])))
            dc*=factors[:,None];dh*=factors[:,None,None];dp*=factors[:,None,None];dec_global_n*=factors;dec_global_h*=factors[:,None]
        while cursor<len(records) and records[cursor][1]<=cutoff:
            mint,mt,mx,fx=records[cursor];ix=groups.get(mint)
            y=np.array([mx>=v for v in [3,5,10]],float);r=np.minimum(pnl([3,5,10],[mx]*3,[fx]*3),[1.7,3.7,8.7])
            decay=2**(-(cutoff-mt)/(86400*np.array([3.,14.])))
            if ix is not None:
                ids=wid[ix];v=own[ix];count[ids]+=1;hit[ids]+=y;pay[ids]+=r;first[ids]=np.minimum(first[ids],mt);last[ids]=mt
                b=v[:,[col[k] for k in ['bought','sold','retained','curve_holder','roundtrip','buy_sol','sell_sol','first_buy']]].astype(float)
                b[:,5:7]=np.log1p(b[:,5:7]);b[:,7]=np.minimum(b[:,7],60)/60;behavior[ids]+=b
                held_hit[ids]+=v[:,col['retained']]*y[0];exit_hit[ids]+=(1-v[:,col['retained']])*y[0]
                for k in range(2):dc[k,ids]+=decay[k];dh[k,ids]+=decay[k]*y;dp[k,ids]+=decay[k]*r
            global_n+=1;global_h+=y;global_p+=r;dec_global_n+=decay;dec_global_h+=decay[:,None]*y
            cursor+=1
        prior=(global_h+1)/(global_n+20);prior_pay=global_p/max(global_n,1)
        dprior=(dec_global_h+1)/(dec_global_n[:,None]+20)
        for row in query.itertuples():
            ix=groups.get(row.mint);f={'mint':row.mint}
            if ix is None:rows.append(f);continue
            ids=wid[ix];v=own[ix].astype(float);cnt=count[ids];rates=(hit[ids]+10*prior)/(cnt[:,None]+10);ev=(pay[ids]+10*prior_pay)/(cnt[:,None]+10)
            b=behavior[ids]/np.maximum(cnt[:,None],1)
            short=(dh[0,ids]+5*dprior[0])/(dc[0,ids,None]+5);long=(dh[1,ids]+5*dprior[1])/(dc[1,ids,None]+5)
            h=np.column_stack([np.log1p(cnt),(cnt>=3).astype(float),np.where(cnt>0,(cutoff-first[ids])/86400,0),np.where(cnt>0,(cutoff-last[ids])/86400,30),
                rates,ev,np.log1p(dc[0,ids]),short,(dp[0,ids,0]+5*prior_pay[0])/(dc[0,ids]+5),
                np.log1p(dc[1,ids]),long,(dp[1,ids,0]+5*prior_pay[0])/(dc[1,ids]+5),b,
                (held_hit[ids]+5*prior[0])/(behavior[ids,2]+5),
                (exit_hit[ids]+5*prior[0])/(cnt-behavior[ids,2]+5),short[:,0]-dprior[0,0],short[:,0]-long[:,0]])
            assert h.shape[1]==len(HISTORY_COLUMNS)
            roles=[('buyers',v[:,col['bought']]>0,v[:,col['buy_sol']]),('sellers',v[:,col['sold']]>0,v[:,col['sell_sol']]),
                   ('holders',v[:,col['retained']]>0,v[:,col['hold_value']]),('curve',v[:,col['curve_holder']]>0,v[:,col['curve_buy_sol']]),
                   ('roundtrip',v[:,col['roundtrip']]>0,v[:,col['buy_sol']])]
            for role,m,w in roles:
                if m.any():
                    a=h[m];weight=w[m];avg=a.mean(0);weighted=np.average(a,axis=0,weights=np.maximum(weight,1e-9));high=a.max(0)
                else:avg=weighted=high=np.full(len(HISTORY_COLUMNS),np.nan)
                for j,name in enumerate(HISTORY_COLUMNS):
                    for agg,values in [('mean',avg),('weighted',weighted),('max',high)]:f['hist_'+role+'_'+name+'_'+agg]=values[j]
                f['hist_'+role+'_known_volume']=float(w[m&(cnt>=3)].sum()/max(w[m].sum(),1e-9))
                f['hist_'+role+'_positive_volume']=float(w[m&(ev[:,0]>0)&(cnt>=3)].sum()/max(w[m].sum(),1e-9))
            # Sequence membership is ranked only within this token's observed snapshot.
            score=v[:,col['buy_sol']]+v[:,col['sell_sol']]+.1*v[:,col['hold_value']]
            selected=np.argsort(-score,kind='stable')[:32]
            # Order the selected participants by observed time; curve-only holders sort last.
            selected=selected[np.argsort(v[selected,col['first_event']],kind='stable')]
            z=np.column_stack([v[selected],h[selected]]);wallet_seq[row.Index,:len(z)]=np.round(z,6);mask[row.Index,:len(z)]=True
            f['hist_market_p3']=prior[0];f['hist_market_short_p3']=dprior[0,0];f['hist_market_long_p3']=dprior[1,0]
            f['hist_buyer_seller_p3_gap']=f['hist_buyers_p3_weighted']-f['hist_sellers_p3_weighted']
            f['hist_buyer_seller_ev3_gap']=f['hist_buyers_ev3_weighted']-f['hist_sellers_ev3_weighted']
            rows.append(f)
        previous=cutoff;print('RICH_HISTORY',day,'resolved',cursor,flush=True)
    return canonical_history_features(pd.DataFrame(rows)),tok.mint.to_numpy(dtype=str),wallet_seq,mask

# Source: scripts/sequence_model.py
"""Small multimodal transformer, fitted from scratch on CPU in every time fold."""
import os
os.environ.setdefault('MKL_CBWR','AVX2')
import gc,time,json,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

def numerical_columns(df):
    return [c for c in df if c not in {'mint','mt','day','split','creator','max_x','final_x'} and pd.api.types.is_numeric_dtype(df[c])]

def signed_log(x):
    x=np.asarray(x,dtype=np.float32);return np.sign(x)*np.log1p(np.minimum(np.abs(x),1e15))

def fit_scale(x):
    v=signed_log(x);v[~np.isfinite(v)]=np.nan
    with np.errstate(invalid='ignore'):
        mean=np.nan_to_num(np.nanmean(v,axis=0),nan=0.);sd=np.nan_to_num(np.nanstd(v,axis=0),nan=1.)
    return mean,np.maximum(sd,.1)

def scale(x,stat,missing=False):
    v=signed_log(x);bad=~np.isfinite(v);z=np.nan_to_num((v-stat[0])/stat[1],nan=0.,posinf=0.,neginf=0.).clip(-8,8)
    return np.concatenate([z,bad.astype(np.float32)],axis=-1) if missing else z

class WalletTapeTransformer(nn.Module):
    def __init__(self,n_global,n_wallet,n_micro,width=48,layers=2):
        super().__init__()
        self.global_net=nn.Sequential(nn.Linear(n_global,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,width))
        self.wallet_net=nn.Sequential(nn.Linear(n_wallet,width),nn.LayerNorm(width),nn.GELU())
        self.micro_net=nn.Sequential(nn.Linear(n_micro,width),nn.LayerNorm(width),nn.GELU())
        self.bytes=nn.Embedding(257,16,padding_idx=0)
        self.char_conv=nn.Conv1d(16,32,5,padding=2);self.char_proj=nn.Linear(32,width)
        self.positions=nn.Parameter(torch.zeros(46,width));self.types=nn.Embedding(4,width)
        encoder=nn.TransformerEncoderLayer(width,4,width*2,dropout=.1,batch_first=True,norm_first=True,activation='gelu')
        self.encoder=nn.TransformerEncoder(encoder,layers,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Linear(64,6))
        # Encoder layers are cloned by PyTorch; initialise them independently.
        for p in self.parameters():
            if p.ndim>1:nn.init.xavier_uniform_(p)
        nn.init.normal_(self.positions,std=.02)
        with torch.no_grad():self.bytes.weight[0].zero_()

    def forward(self,g,w,m,text,valid):
        a=self.global_net(g)[:,None,:]+self.types.weight[0]
        b=self.char_proj(torch.nn.functional.gelu(self.char_conv(self.bytes(text).transpose(1,2))).amax(-1))[:,None,:]+self.types.weight[1]
        c=self.wallet_net(w)+self.types.weight[2];d=self.micro_net(m)+self.types.weight[3]
        x=torch.cat([a,b,c,d],dim=1)+self.positions
        padding=torch.cat([torch.zeros((len(g),2),dtype=torch.bool),~valid,torch.zeros((len(g),12),dtype=torch.bool)],dim=1)
        x=self.encoder(x,src_key_padding_mask=padding)
        return self.head(x[:,0])

def train_predict(df,arrays,day,epochs=5,seed=42,width=48,layers=2):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled=False;torch.backends.mha.set_fastpath_enabled(False)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    old,cal,val=split_day(df,day)
    lookup=pd.Index(df.mint);tr=lookup.get_indexer(old.mint);query=pd.concat([cal,val],ignore_index=True);ix=lookup.get_indexer(query.mint)
    cols=numerical_columns(df);g=df[cols].to_numpy(np.float32)
    global_stat=fit_scale(g[tr])
    sample=tr[np.random.default_rng(seed).choice(len(tr),min(len(tr),5000),replace=False)]
    wallet_stat=fit_scale(arrays['wallet'][sample][arrays['mask'][sample]])
    micro_stat=fit_scale(arrays['micro'][tr].reshape(-1,arrays['micro'].shape[-1]))
    def tensors(indices):
        return [torch.from_numpy(scale(g[indices],global_stat,missing=True)),
                torch.from_numpy(scale(arrays['wallet'][indices],wallet_stat)),
                torch.from_numpy(scale(arrays['micro'][indices],micro_stat)),
                torch.from_numpy(arrays['text'][indices].astype(np.int64)),torch.from_numpy(arrays['mask'][indices])]
    train=tensors(tr);predict=tensors(ix)
    y=np.column_stack([(old.max_x.to_numpy()>=k).astype(np.float32) for k in LEVELS]);yt=torch.from_numpy(y)
    reward=np.column_stack([np.minimum(pnl(np.full(len(old),k),old.max_x,old.final_x),k-1.3)/k for k in LEVELS]).astype(np.float32);rt=torch.from_numpy(reward)
    weights=torch.from_numpy((2**(-(old.mt.max()-old.mt.to_numpy())/(14*86400))).astype(np.float32))
    net=WalletTapeTransformer(train[0].shape[-1],train[1].shape[-1],train[2].shape[-1],width,layers)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.03)
    rng=np.random.default_rng(seed);started=time.time()
    for epoch in range(epochs):
        net.train();total=0.
        for indices in np.array_split(rng.permutation(len(tr)),max(1,int(np.ceil(len(tr)/128)))):
            output=net(*(t[indices] for t in train));bce=nn.functional.binary_cross_entropy_with_logits(output[:,:3],yt[indices],reduction='none').mean(1)
            reg=nn.functional.smooth_l1_loss(output[:,3:],rt[indices],reduction='none').mean(1)
            loss=((bce+.3*reg)*weights[indices]).mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();total+=float(loss.detach())*len(indices)
        print('TRANSFORMER_EPOCH',day,epoch+1,round(total/len(tr),5),round(time.time()-started,1),flush=True)
    net.eval();probs=[];payoffs=[]
    with torch.inference_mode():
        for start in range(0,len(ix),256):
            output=net(*(t[start:start+256] for t in predict));probs.append(torch.sigmoid(output[:,:3]).numpy());payoffs.append(output[:,3:].numpy()*LEVELS)
    prob=np.concatenate(probs);payoff=np.concatenate(payoffs)
    metadata=dict(parameters=sum(p.numel() for p in net.parameters()),epochs=epochs,width=width,layers=layers,seconds=round(time.time()-started,1),train_tokens=len(old),calibration_tokens=len(cal),features=len(cols))
    del net,opt,train,predict;gc.collect()
    return cal,val,prob[:len(cal)],prob[len(cal):],payoff[:len(cal)],payoff[len(cal):],metadata

def load_rich(root):
    root=Path(root);base=pd.read_parquet(root/'cache/features_v2.parquet')
    own=pd.read_parquet(root/'cache/rich/own_features.parquet');hist=canonical_history_features(pd.read_parquet(root/'cache/rich/history.parquet'))
    overlap=set(base)&set(own)-{'mint'}
    assert not overlap,overlap
    df=base.merge(own,on='mint',validate='one_to_one').merge(hist,on='mint',validate='one_to_one').sort_values(['mt','mint']).reset_index(drop=True)
    a=np.load(root/'cache/rich/sequences.npz');b=np.load(root/'cache/rich/wallet_sequence.npz')
    ia=pd.Index(a['mint']).get_indexer(df.mint);ib=pd.Index(b['mint']).get_indexer(df.mint);assert (ia>=0).all() and (ib>=0).all()
    arrays=dict(micro=a['micro'][ia],text=a['text'][ia],wallet=b['wallet'][ib],mask=b['mask'][ib])
    return df,arrays
# Source: scripts/train_rich.py
"""Broad-feature trees and a CPU transformer under identical walk-forward splits."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd

VARIANTS=['tree15','tree31','transformer','transformer_payoff','blend','treepay15','treepay31']

def scores_day(df,arrays,day,epochs=5,variants=None):
    result={};start=time.time()
    required=set(VARIANTS if variants is None else variants)
    if 'blend' in required:required.add('tree15')
    for leaves in [15,31]:
        if f'tree{leaves}' not in required:continue
        cfg=dict(family='full',task='class',leaves=leaves,child=150,trees=350)
        cal,val,cp,vp=fold_scores(df,day,cfg)
        result[f'tree{leaves}_cp']=cp;result[f'tree{leaves}_vp']=vp
    for leaves in [15,31]:
        if f'treepay{leaves}' not in required:continue
        cfg=dict(family='full',task='payoff',leaves=leaves,child=150,trees=350)
        cal,val,cp,vp=fold_scores(df,day,cfg)
        result[f'treepay{leaves}_cp']=cp;result[f'treepay{leaves}_vp']=vp
    if required.intersection({'transformer','transformer_payoff','blend'}):
        cal,val,cp,vp,rp,rv,meta=train_predict(df,arrays,day,epochs=epochs)
        result.update(transformer_cp=cp,transformer_vp=vp,transformer_payoff_cp=rp,transformer_payoff_vp=rv)
    else:
        meta=dict(engine='lightgbm',device='cpu',variants=sorted(required),
                  neural_training_skipped=True)
    def rank(reference,query):
        return np.column_stack([np.searchsorted(np.sort(reference[:,j]),query[:,j],side='right')/len(reference) for j in range(3)])
    if 'blend' in required:
        result['blend_cp']=(rank(result['tree15_cp'],result['tree15_cp'])+rank(cp,cp))/2
        result['blend_vp']=(rank(result['tree15_cp'],result['tree15_vp'])+rank(cp,vp))/2
    result['cal_mint']=cal.mint.to_numpy(dtype=str);result['val_mint']=val.mint.to_numpy(dtype=str)
    meta.update(seconds_total=round(time.time()-start,1));return result,meta

def generate(root,epochs=5,limit=None,shard=0,shards=1):
    root=Path(root);out=root/'cache/rich_scores';out.mkdir(exist_ok=True,parents=True)
    df,arrays=load_rich(root);days=sorted(df.loc[df.split.eq('train'),'day'].unique())
    if limit:days=days[:limit]
    days=[day for i,day in enumerate(days) if i%shards==shard]
    for day in days:
        dest=out/f'{day}.npz'
        if dest.exists():continue
        r,m=scores_day(df,arrays,day,epochs)
        temp=out/f'{day}.tmp.npz';np.savez_compressed(temp,**r);temp.replace(dest)
        (out/f'{day}.json').write_text(json.dumps(m,indent=2));print('RICH_FOLD_DONE',day,m,flush=True)

def add_payoff_scores(root,shard=0,shards=1):
    root=Path(root);df,_=load_rich(root);out=root/'cache/rich_scores'
    days=sorted(df.loc[df.split.eq('train'),'day'].unique())
    for i,day in enumerate(days):
        if i%shards!=shard:continue
        dest=out/f'{day}.npz';wait_start=time.time()
        while not dest.exists():
            if time.time()-wait_start>900:raise TimeoutError(str(dest))
            time.sleep(2)
        with np.load(dest) as saved:r={k:saved[k] for k in saved.files}
        if 'treepay31_vp' in r:continue
        for leaves in [15,31]:
            cfg=dict(family='full',task='payoff',leaves=leaves,child=150,trees=350)
            cal,val,cp,vp=fold_scores(df,day,cfg)
            assert np.array_equal(cal.mint,r['cal_mint']) and np.array_equal(val.mint,r['val_mint'])
            r[f'treepay{leaves}_cp']=cp;r[f'treepay{leaves}_vp']=vp
        temp=out/f'{day}.payoff.tmp.npz';np.savez_compressed(temp,**r);temp.replace(dest)
        print('PAYOFF_FOLD_DONE',day,flush=True)

def evaluate(root,development_only=False):
    from sklearn.metrics import roc_auc_score,average_precision_score
    root=Path(root);out=root/'reports/rich';out.mkdir(exist_ok=True,parents=True)
    df,_=load_rich(root);days=sorted(df.loc[df.split.eq('train'),'day'].unique());dev=days[:-7];validation=days[-7:]
    ps=policies()+[dict(kind='quantile_ev',q=q,target=float(k)) for q in [1.,2.,5.] for k in LEVELS]
    rows=[];quality=[]
    for day in dev:
        _,cal,val=split_day(df,day);f=np.load(root/f'cache/rich_scores/{day}.npz')
        assert np.array_equal(f['cal_mint'],cal.mint) and np.array_equal(f['val_mint'],val.mint)
        for vi,variant in enumerate(VARIANTS):
            cp=f[variant+'_cp'];vp=f[variant+'_vp'];y=val.max_x.to_numpy()>=3
            quality.append(dict(day=day,variant=variant,auc3=roc_auc_score(y,vp[:,0]),ap3=average_precision_score(y,vp[:,0]),positive_rate=float(y.mean())))
            for pi,policy in enumerate(ps):
                tp=decide_policy(cal,cp,vp,policy);r=pnl(tp,val.max_x,val.final_x)
                rows.append(dict(variant=vi,policy=pi,day=day,taken=int((tp>0).sum()),pnl=float(r.sum())))
    d=pd.DataFrame(rows);d.to_csv(out/'development_daily.csv',index=False);pd.DataFrame(quality).to_csv(out/'development_quality.csv',index=False)
    rank=d.groupby(['variant','policy']).agg(pnl=('pnl','sum'),taken=('taken','sum'),best=('pnl','max'),worst=('pnl','min'),active_days=('taken',lambda x:int((x>0).sum())),positive_days=('pnl',lambda x:int((x>0).sum())),negative_days=('pnl',lambda x:int((x<0).sum()))).reset_index()
    rank['without_best_day']=rank.pnl-rank.best;rank['eligible']=(rank.taken>=50)&(rank.active_days>=10)&(rank.without_best_day>0)
    rank['objective']=rank.without_best_day+.5*rank.worst;rank=rank.sort_values(['eligible','objective'],ascending=False);rank.to_csv(out/'development_ranking.csv',index=False)
    best=rank.iloc[0];selection=dict(variant=VARIANTS[int(best.variant)],policy=ps[int(best.policy)],development_eligible=bool(best.eligible),development_pnl=float(best.pnl),development_takes=int(best.taken),without_best_day=float(best.without_best_day),development_days=dev,validation_days=validation,adaptive_validation=True,epochs=5)
    (out/'selection_before_validation.json').write_text(json.dumps(selection,indent=2));print('RICH_SELECTION',selection,flush=True)
    variant_selections={v:ps[int(rank.loc[rank.variant.eq(i)].iloc[0].policy)] for i,v in enumerate(VARIANTS)}
    (out/'variant_policies_before_validation.json').write_text(json.dumps(variant_selections,indent=2))
    if development_only:return selection
    rows=[];diagnostic=[];comparison=[]
    for day in validation:
        _,cal,val=split_day(df,day);f=np.load(root/f'cache/rich_scores/{day}.npz')
        v=selection['variant'];tp=decide_policy(cal,f[v+'_cp'],f[v+'_vp'],selection['policy'])
        rows.append(dict(day=day,tokens=len(val),taken=int((tp>0).sum()),hits=int(((tp>0)&(val.max_x.to_numpy()>=tp)).sum()),pnl=float(pnl(tp,val.max_x,val.final_x).sum()),skip_all=0.))
        for v in VARIANTS:
            y=val.max_x.to_numpy()>=3;diagnostic.append(dict(day=day,variant=v,auc3=roc_auc_score(y,f[v+'_vp'][:,0]),ap3=average_precision_score(y,f[v+'_vp'][:,0])))
            target=decide_policy(cal,f[v+'_cp'],f[v+'_vp'],variant_selections[v])
            comparison.append(dict(day=day,variant=v,taken=int((target>0).sum()),pnl=float(pnl(target,val.max_x,val.final_x).sum())))
    wf=pd.DataFrame(rows);wf.to_csv(out/'walk_forward.csv',index=False);pd.DataFrame(diagnostic).to_csv(out/'validation_quality.csv',index=False)
    pd.DataFrame(comparison).to_csv(out/'variant_walk_forward.csv',index=False)
    selection.update(validation_pnl=float(wf.pnl.sum()),validation_takes=int(wf.taken.sum()),validation_negative_days=int(wf.pnl.lt(0).sum()))
    (out/'selection.json').write_text(json.dumps(selection,indent=2));print(wf.to_string(index=False),flush=True)
    print('RICH_RESULT',selection,flush=True)

# Source: scripts/rich_pipeline.py
"""Offline rebuild and delivery for the wallet/tape transformer experiment."""
from pathlib import Path
import gc,hashlib,json,time
import numpy as np
import pandas as pd

def rebuild(data,root):
    data=Path(data);root=Path(root);cache=root/'cache';cache.mkdir(parents=True,exist_ok=True)
    start=time.time()
    source={n:hashlib.sha256((data/n).read_bytes()).hexdigest() for n in
            ['train.csv','train_archive.csv','test.csv','sample_submission.csv','pumpfun_token_creation.csv']}
    (root/'data_source.json').write_text(json.dumps(source,indent=2))
    base,edges=build_base(data)
    recent=recent_reputation(base,edges)
    features=reputation(base,edges,ranking_path=root/'wallet_ranking.csv.gz',learn_archive=True)
    features=features.merge(recent,on='mint',validate='one_to_one',how='left')
    features.to_parquet(cache/'features_v2.parquet',index=False)
    del base,edges,recent,features;gc.collect()
    build_rich(data,cache/'rich')
    f,m,w,mask=build_history(read_tokens(data),pd.read_parquet(cache/'rich/participants.parquet'))
    f.to_parquet(cache/'rich/history.parquet',index=False)
    np.savez_compressed(cache/'rich/wallet_sequence.npz',mint=m,wallet=w,mask=mask)
    catalog=json.loads((cache/'rich/feature_catalog.json').read_text())
    catalog.update(wallet_sequence=PARTICIPANT_COLUMNS+HISTORY_COLUMNS,history_features=list(f.columns))
    (root/'feature_catalog.json').write_text(json.dumps(catalog,indent=2))
    del f,m,w,mask;gc.collect()
    df,arrays=load_rich(root)
    fingerprints=[]
    for col in numerical_columns(df):
        v=df[col].to_numpy(float);canonical=np.round(np.nan_to_num(v,nan=0.,posinf=1e100,neginf=-1e100),8)
        fingerprints.append(dict(feature=col,sha256=hashlib.sha256(canonical.tobytes()+np.isnan(v).tobytes()).hexdigest()))
    pd.DataFrame(fingerprints).to_csv(root/'feature_fingerprints.csv',index=False)
    return df,arrays

def conservative(policy):
    if policy['kind'].startswith('quantile'):
        return dict(kind='quantile_ev',q=max(.5,policy['q']/2),target=policy['target'])
    return dict(kind='ev',z=max(1.,policy['z']+.5),margin=max(.15,policy['margin']+.15))

def development_check(df,arrays,selection,out,score_cache=None):
    """Requalify the fixed candidate with the SAME guarded rule on earlier days.

    No model/threshold search here. In particular, historical eligibility of a
    rank-only rule cannot certify the corrected policy or a different rotation.
    """
    variant=selection['variant'];rows=[]
    policies=[selection['policy'],conservative(selection['policy'])]
    for day in sorted(df.loc[df.split.eq('train'),'day'].unique())[:-7]:
        _,cal,val=split_day(df,day)
        if score_cache is None:
            r,_=scores_day(df,arrays,day,selection['epochs'],variants=[variant])
        else:r=np.load(Path(score_cache)/f'{day}.npz')
        assert np.array_equal(r['cal_mint'],cal.mint) and np.array_equal(r['val_mint'],val.mint)
        for strict,rule in enumerate(policies):
            tp=decide_policy(cal,r[variant+'_cp'],r[variant+'_vp'],rule)
            rows.append(dict(day=day,conservative=bool(strict),taken=int((tp>0).sum()),
                             pnl=float(pnl(tp,val.max_x,val.final_x).sum())))
        print('DEVELOPMENT',day,rows[-2:],flush=True)
    table=pd.DataFrame(rows,columns=['day','conservative','taken','pnl'])
    table.to_csv(Path(out)/'development_guarded.csv',index=False)
    result={}
    for strict in [False,True]:
        t=table.loc[table.conservative.eq(strict)]
        takes=int(t.taken.sum());active=int(t.taken.gt(0).sum())
        without_best=float(t.pnl.sum()-t.pnl.max()) if len(t) else 0.
        result['conservative' if strict else 'primary']=dict(takes=takes,active_days=active,
            pnl=float(t.pnl.sum()),without_best_day=without_best,
            eligible=bool(takes>=50 and active>=10 and without_best>0))
    (Path(out)/'development_gate.json').write_text(json.dumps(result,indent=2))
    return result

def validate(df,arrays,selection,out,score_cache=None):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    variant=selection['variant'];policy=selection['policy'];strict=conservative(policy)
    development=development_check(df,arrays,selection,out,score_cache)
    rows=[];strict_rows=[];admission=[]
    for day in sorted(df.loc[df.split.eq('train'),'day'].unique())[-7:]:
        _,cal,val=split_day(df,day)
        if score_cache is None:
            r,meta=scores_day(df,arrays,day,selection['epochs'],variants=[variant])
        else:r=np.load(Path(score_cache)/f'{day}.npz')
        assert np.array_equal(r['cal_mint'],cal.mint) and np.array_equal(r['val_mint'],val.mint)
        for rule,table in [(policy,rows),(strict,strict_rows)]:
            tp,audit=policy_decision(cal,r[variant+'_cp'],r[variant+'_vp'],rule)
            admission.extend(dict(day=day,conservative=table is strict_rows,**a) for a in audit)
            table.append(dict(day=day,tokens=len(val),taken=int((tp>0).sum()),
                hits=int(((tp>0)&(val.max_x.to_numpy()>=tp)).sum()),
                pnl=float(pnl(tp,val.max_x,val.final_x).sum()),skip_all=0.))
    wf=pd.DataFrame(rows);swf=pd.DataFrame(strict_rows)
    wf.to_csv(out/'walk_forward.csv',index=False);swf.to_csv(out/'walk_forward_conservative.csv',index=False)
    (out/'calibration_admission.json').write_text(json.dumps(admission,indent=2,allow_nan=False))
    def passed(t,key):return bool(development[key]['eligible'] and t.pnl.sum()>0 and t.pnl.lt(0).sum()<=3 and t.taken.sum()>=10)
    use_strict=not passed(wf,'primary');chosen=swf if use_strict else wf
    result=dict(selection=selection,policy=strict if use_strict else policy,
                conservative=use_strict,passed=passed(chosen,'conservative' if use_strict else 'primary'),pnl=float(chosen.pnl.sum()),
                takes=int(chosen.taken.sum()),negative_days=int(chosen.pnl.lt(0).sum()),adaptive_validation=True,
                admission_version=1,development=development)
    (out/'validation_gate.json').write_text(json.dumps(result,indent=2))
    print('PRIMARY WALK-FORWARD\n'+wf.to_string(index=False),flush=True)
    if use_strict:print('CONSERVATIVE WALK-FORWARD\n'+swf.to_string(index=False),flush=True)
    print('GATE',result,flush=True)
    return result

def predict(df,arrays,data,gate,out):
    out=Path(out);test=df.loc[df.split.eq('test')];assert test.day.nunique()==1
    day=test.day.iloc[0];r,meta=scores_day(df,arrays,day,gate['selection']['epochs'],variants=[gate['selection']['variant']])
    _,cal,val=split_day(df,day);variant=gate['selection']['variant']
    assert np.array_equal(r['cal_mint'],cal.mint) and np.array_equal(r['val_mint'],val.mint)
    raw,audit=policy_decision(cal,r[variant+'_cp'],r[variant+'_vp'],gate['policy'])
    (out/'test_calibration_admission.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    tp=raw if gate['passed'] else np.zeros(len(val))
    sub=pd.DataFrame(dict(mint=val.mint.to_numpy(),tp=tp))
    sample=pd.read_csv(Path(data)/'sample_submission.csv',usecols=['mint'])
    sub=sample.merge(sub,on='mint',how='left',validate='one_to_one')
    assert len(sub)==len(test) and sub.tp.notna().all() and (sub.tp.eq(0)|sub.tp.between(3,100)).all()
    sub.to_csv(out/'submission.csv',index=False)
    scores=pd.DataFrame(r[variant+'_vp'],columns=['score3','score5','score10'])
    scores.insert(0,'mint',val.mint.to_numpy());scores['raw_tp']=raw;scores['tp']=tp
    scores.to_csv(out/'test_predictions.csv',index=False)
    np.savez_compressed(out/'test_all_scores.npz',**r)
    (out/'test_training.json').write_text(json.dumps(meta,indent=2))
    print('TEST',len(sub),'takes',int(sub.tp.gt(0).sum()),flush=True)
    return sub

SELECTION = {'variant': 'treepay15', 'policy': {'kind': 'quantile', 'q': 1.0, 'target': 3.0}, 'epochs': 5, 'admission_version': 1, 'history_precision_decimals': 8, 'adaptive_validation': True, 'model_configuration_frozen': True, 'origin': 'reports/rich-stable/selection_before_validation.json', 'development_requalified_each_rotation': True}
features,arrays=rebuild(DATA,ROOT)
print('Numeric features:',len(numerical_columns(features)))
print('Social input audit:',json.loads((ROOT/'cache/rich/social_audit.json').read_text()))

# Last seven training days, before any test prediction.
gate=validate(features,arrays,SELECTION,ROOT)

submission=predict(features,arrays,DATA,gate,ROOT)
print(submission.head())
runtime['elapsed_seconds']=round(time.time()-START,1)
from threadpoolctl import threadpool_info
runtime['threadpools']=threadpool_info()
Path('runtime.json').write_text(json.dumps(runtime,indent=2))
print('Runtime:',runtime['elapsed_seconds'],'seconds')
```
