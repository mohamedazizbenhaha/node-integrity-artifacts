"""Part B: unshared drift of replicate units sharing a medium.  python analysis/measure_drift.py"""
import sys; sys.path.insert(0, 'analysis')
from common import *
import json
rng = np.random.default_rng(20261126)
DELTA = 0.45          # %/day, the simulator's shared drift rate (params.yaml drift.delta_per_day)
SIM_RANGE = (0.10 * DELTA, 0.50 * DELTA)  # swept unshared spread, %/day

def ols(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    xm = x.mean(); b = ((x - xm) * (y - y.mean())).sum() / ((x - xm) ** 2).sum()
    r = y - y.mean() - b * (x - xm)
    se = np.sqrt((r ** 2).sum() / max(len(x) - 2, 1) / ((x - xm) ** 2).sum())
    return b, se, r

def peers_logratio(L, i):
    """log y_i - median of the peers' log y (median of one peer = that peer)"""
    others = [j for j in range(L.shape[1]) if j != i]
    return L[:, i] - np.median(L[:, others], axis=1)

# ---------------------------------------------------------------- M2: cycle peaks, batch pairs
def cycle_table(seg, units):
    d = pd.read_csv(PROC + f'series_{seg}_10min.csv')
    ev = np.flatnonzero(d.medium_replacement.values == 1)
    rows = []
    V = {u: pd.Series(d['V_' + u].values).rolling(6, center=True, min_periods=3).median().values for u in units}
    for a, b in zip(ev[:-1], ev[1:]):
        n = b - a
        if n < 72: continue                      # shorter than 12 h
        w = slice(a, a + min(n, 216))            # first 1.5 days
        if d.masked.values[a:b].mean() > 0.2: continue
        pk = [np.nanmax(V[u][w]) for u in units]
        if min(pk) < 5.0: continue               # nothing to read (PBS / 0 mg/L rinse, or dead cell)
        rows.append(dict(seg=seg, day=d.sheet_day.values[a], block=int(d.block_id.values[a]), **{u: p for u, p in zip(units, pk)}))
    return pd.DataFrame(rows)

def slope_boot(x, y, nb=2000):
    b, se, r = ols(x, y)
    bs = []
    n = len(x)
    for _ in range(nb):
        k = rng.integers(0, n, n)
        if np.ptp(x[k]) == 0: continue
        bs.append(ols(x[k], y[k])[0])
    return b, np.std(bs), np.percentile(bs, [2.5, 97.5]), r.std(ddof=2)

res = []
for seg, grp, units in [('AB219', 'batch_AB', ['BA', 'BB']), ('AB328', 'batch_AB', ['BA', 'BB']), ('AB730', 'batch_AB', ['BA', 'BB']),
                        ('ABRext', 'batch_AB', ['BA', 'BB']), ('CD', 'batch_CD', ['BC', 'BD'])]:
    ct = cycle_table(seg, units)
    ct.to_csv(PROC + f'cycle_peaks_{seg}.csv', index=False)
    for blk, g in ct.groupby('block'):
        span = g.day.max() - g.day.min()
        if len(g) < 8 or span < 15: continue
        x = g.day.values; L = np.log(g[units].values)
        c = L[:, 0] - L[:, 1]
        b, sb, ci, rs = slope_boot(x, c)
        shared = ols(x, L.mean(1))[0]
        res.append(dict(method='cycle peak', group=grp, seg=seg, block=blk, n_units=2, n_cycles=len(g), span_days=round(span, 1),
                        slope_logratio_pct_day=100 * b, se=100 * sb, lo=100 * ci[0], hi=100 * ci[1], resid_sd_pct=100 * rs,
                        shared_slope_pct_day=100 * shared))

# ---------------------------------------------------------------- M1: block-level log ratio, flow triplicates
def clean_runs(d, minblocks):
    ok = (d.masked.values == 0)
    runs = []; s = None
    for i, o in enumerate(ok):
        if o and s is None: s = i
        if (not o or i == len(ok) - 1) and s is not None:
            e = i if not o else i + 1
            if e - s >= minblocks and d.block_id.values[s] == d.block_id.values[e - 1]: runs.append((s, e))
            s = None
    return runs

flow_rows = []
for seg, grp, units in [('FlowABC', 'flow_ABC', ['A', 'B', 'C']), ('FlowDEF', 'flow_DEF', ['D', 'E', 'F'])]:
    d = pd.read_csv(PROC + f'series_{seg}_10min.csv')
    for stg in '123':
        cols = ['V_' + u + stg for u in units]
        runs = []
        for (s0, e0) in clean_runs(d, 72):       # unmasked runs of >= 12 h
            sd_ = d.iloc[s0:e0]
            if (sd_[cols] < 5).any().any(): continue
            L = np.log(sd_[cols].values)
            runs.append(dict(day=sd_.sheet_day.mean(), L=L, n=len(sd_)))
        if len(runs) < 5: continue
        x = np.array([r['day'] for r in runs])
        C = np.array([[np.median(peers_logratio(r['L'], i)) for i in range(len(units))] for r in runs])   # run level, per unit
        # within-run noise of the statistic (10-min blocks and 1-h medians), pooled over runs
        w10 = np.concatenate([peers_logratio(r['L'], i) - np.median(peers_logratio(r['L'], i)) for r in runs for i in range(len(units))])
        w60 = np.concatenate([(lambda c: pd.Series(c).groupby(np.arange(len(c)) // 6).median().values - np.median(c))(peers_logratio(r['L'], i)) for r in runs for i in range(len(units))])
        for i, u in enumerate(units):
            b_, sb, ci, rs = slope_boot(x, C[:, i], nb=1000)
            res.append(dict(method='run level log-ratio', group=grp, seg=seg + f' stage{stg}', block=f'{x[0]:.1f}-{x[-1]:.1f}', n_units=len(units), unit=u,
                            n_cycles=len(runs), span_days=round(x[-1] - x[0], 1), slope_logratio_pct_day=100 * b_, se=100 * sb, lo=100 * ci[0], hi=100 * ci[1],
                            resid_sd_pct=100 * rs, shared_slope_pct_day=np.nan, within_run_sd10_pct=100 * w10.std(), within_run_sd60_pct=100 * w60.std()))
R = pd.DataFrame(res)
R.to_csv(PROC + 'drift_slopes.csv', index=False)
pd.set_option('display.width', 220)
print(R.round(3).to_string())

# ---------------------------------------------------------------- pooled unshared drift per group
def pooled(df, n_units, nb=4000):
    """sigma_delta (%/day): rms of log-ratio slopes / sqrt(1 + 1/(n-1)), noise-corrected by mean squared se"""
    fac = np.sqrt(1 + 1 / (n_units - 1))
    s = df.slope_logratio_pct_day.values; se = df.se.values
    if len(s) == 0: return None
    def est(i):
        raw = np.sqrt(np.mean(s[i] ** 2)) / fac
        cor = np.sqrt(max(np.mean(s[i] ** 2) - np.mean(se[i] ** 2), 0)) / fac
        return raw, cor
    raw, cor = est(np.arange(len(s)))
    bs = np.array([est(rng.integers(0, len(s), len(s))) for _ in range(nb)])
    return dict(n=len(s), raw=raw, raw_ci=np.percentile(bs[:, 0], [2.5, 97.5]), corrected=cor, corr_ci=np.percentile(bs[:, 1], [2.5, 97.5]))

out = {}
for key, sel in {'batch AB (cycle peaks, 2 units)': (R.group == 'batch_AB') & (R.method == 'cycle peak'),
                 'batch CD (cycle peaks, 2 units)': (R.group == 'batch_CD') & (R.method == 'cycle peak'),
                 'batch AB + CD pooled': (R.method == 'cycle peak'),
                 'flow ABC (run-level log-ratio, 3 units, 3 stages)': (R.group == 'flow_ABC'),
                 'flow DEF (run-level log-ratio, 3 units, 3 stages)': (R.group == 'flow_DEF'),
                 'flow stage 1 only': (R.method == 'run level log-ratio') & R.seg.str.contains('stage1')}.items():
    df = R[sel]
    nu = int(df.n_units.iloc[0]) if len(df) else 2
    out[key] = pooled(df, nu)
    print(key, out[key])
json.dump(out, open(PROC + 'drift_pooled.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
print('sim: delta = %.2f %%/day; swept unshared spread %.3f - %.3f %%/day (0.1-0.5 of delta), headline 0.25 -> %.3f' % (DELTA, SIM_RANGE[0], SIM_RANGE[1], 0.25 * DELTA))
