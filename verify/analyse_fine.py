"""Tables for the declared re-run (verify/RERUN-PLAN.md) from verify/rerun_fine_records.json.
python verify/analyse_fine.py > verify/rerun_fine_tables.txt"""
import json, math
import numpy as np, pandas as pd

d = json.load(open('verify/rerun_fine_records.json'))
G = d['grid']
df = pd.DataFrame(d['records'], columns=d['fields'])
SEGS = d['segments']
L10, L50 = 10 / (14 * 0.45), 50 / (14 * 0.45)
SETS = {'3 onsets (protocol)': [0.10, 0.30, 0.50], '9 onsets': d['fracs']}
DETS = ['common', 'arm_greybox', 'arm_physpeer', 'arm_peer', 'pasad', 'zscore', 'cusum_raw', 'linres', 'kalman', 'gpres',
        'gpvar', 'level', 'rate', 'zero', 'floor']


def rho_star(P, tg=0.9):
    ok = np.flatnonzero(np.asarray(P) >= tg)
    if ok.size == 0:
        return math.inf
    i = ok[0]
    if i == 0:
        return G[0]
    f = (tg - P[i - 1]) / (P[i] - P[i - 1])
    return float(np.exp(np.log(G[i - 1]) + f * (np.log(G[i]) - np.log(G[i - 1]))))


def hits(sub):
    H = np.zeros((len(SEGS), len(G)))
    C = np.zeros_like(H)
    for (s, r), g in sub.groupby(['seg', 'r']):
        H[s, G.index(r)] += g.detected.sum()
        C[s, G.index(r)] += len(g)
    return H, C


def f(x):
    return '> 50' if math.isinf(x) else f'{x:.1f}'


print('thresholds', {k: round(v, 3) for k, v in d['thresholds'].items()})
print('held-out FA / unit-day', {k: round(v, 3) for k, v in d['heldout_fa'].items()})
summary = {}
for form in ('mult', 'add'):
    for sname, fr in SETS.items():
        sub0 = df[(df.form == form) & (df.frac.round(2).isin([round(x, 2) for x in fr]))]
        print(f'\n=== {form}, {sname}: trials per grid point = {len(sub0[sub0.det == "common"]) // len(G)}')
        print('detector | rho* | 95 % segment bootstrap | leave-one-segment-out | A/B pair (4 seg) | C/D pair (1 seg) | margin 10 % | margin 50 % | P at 7.94->(7,10) / 14 / 16 / 20')
        rng = np.random.default_rng(20261125)
        for det in DETS:
            H, C = hits(sub0[sub0.det == det])
            P = H.sum(0) / C.sum(0)
            rs = rho_star(P)
            bo = [rho_star(H[b].sum(0) / np.maximum(C[b].sum(0), 1)) for b in (rng.integers(0, 5, 5) for _ in range(2000))]
            lo, hi = np.quantile(bo, [0.025, 0.975], method='inverted_cdf')
            loso = [rho_star(np.delete(H, s, 0).sum(0) / np.delete(C, s, 0).sum(0)) for s in range(5)]
            ab = rho_star(H[:4].sum(0) / C[:4].sum(0))
            cd = rho_star(H[4] / C[4])
            summary[(form, sname, det)] = dict(rho=rs, ci=(lo, hi), loso=(min(loso), max(loso)), ab=ab, cd=cd, P=P.tolist())
            pp = [P[G.index(x)] for x in (7, 10, 14, 16, 20)]
            print(f'{det:12s} | {f(rs)} | {f(lo)}-{f(hi)} | {f(min(loso))}-{f(max(loso))} | {f(ab)} | {f(cd)} | '
                  f'{rs / L10:.1f} | {rs / L50:.2f} | ' + ' '.join(f'{x:.2f}' for x in pp))
        # attacker's view: best non-floor check and the union of all non-floor detectors and checks
        cand = [x for x in DETS if x != 'floor']
        best = min(cand, key=lambda x: summary[(form, sname, x)]['rho'])
        print(f'best check (floor excluded): {best}')
        for lab, dets in ((f'best ({best})', [best]), ('union of all 14 (floor excluded)', cand)):
            u = sub0[sub0.det.isin(dets)].copy()
            u['tt'] = np.where(u.detected, u.delay_d, np.inf)
            g = u.groupby(['seg', 'unit', 'frac', 'r']).agg(tt=('tt', 'min'), win=('window_d', 'first')).reset_index()
            g['t'] = np.where(np.isfinite(g.tt), g.tt, g.win)
            g['err'] = np.minimum(g.r * 0.45 * g.t, 100)
            g['det'] = np.isfinite(g.tt)
            rows = []
            for r in (5, 7, 10, 14, 16, 20, 30, 50):
                x = g[g.r == r]
                ea = x[x.det].err
                rows.append(f'{r:g}: det {x.det.mean():.2f}, pass10 {(x.err >= 10).mean():.2f}, pass50 {(x.err >= 50).mean():.2f}, '
                            f'median err at alarm {np.median(ea):.0f} %' if len(ea) else f'{r:g}: no alarm')
            print('  ' + lab + ':\n    ' + '\n    '.join(rows))
# floor bound for multiplicative ramps: slowest rate that takes the reading below 1/37 of V_ref within the trial window
w = df[(df.det == 'level') & (df.form == 'mult') & (df.r == 20)].window_d
q = 1 - math.exp(-d['thresholds']['level'])
print(f'\nfloor bound (reading to 1/{math.exp(d["thresholds"]["level"]):.0f} of V_ref): {q / (0.0045 * 14):.1f} delta for 14 d; '
      f'window median {w.median():.1f} d -> {q / (0.0045 * w.median()):.1f} delta; shortest {w.min():.1f} d -> {q / (0.0045 * w.min()):.1f} delta')
