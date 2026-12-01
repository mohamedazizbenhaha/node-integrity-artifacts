"""Tables for check A (verify/RERUN-PLAN-2.md) from verify/cyclepeak_records.json.
python verify/analyse_cyclepeak.py > verify/cyclepeak_tables.txt"""
import json, math
import numpy as np, pandas as pd
d = json.load(open('verify/cyclepeak_records.json'))
G = d['grid']; SEGS = d['segments']
df = pd.DataFrame(d['records'], columns=d['fields'])
L10, L50 = 10 / (14 * 0.45), 50 / (14 * 0.45)
SETS = {'3 onsets (protocol)': [0.10, 0.30, 0.50], '9 onsets': d['fracs']}
LAB = {1: 'primary (counted once, calibration-part threshold)', 2: 'sensitivity (counted twice)', 3: 'diagnostic (threshold set on held-out clean cycles, rate 1/30)', 4: 'diagnostic 2 (threshold set so a clean 14-day window alarms with probability 0.20)'}

def rho_star(P, tg=0.9):
    ok = np.flatnonzero(np.asarray(P) >= tg)
    if ok.size == 0: return math.inf
    i = ok[0]
    if i == 0: return G[0]
    f = (tg - P[i-1]) / (P[i] - P[i-1])
    return float(np.exp(np.log(G[i-1]) + f * (np.log(G[i]) - np.log(G[i-1]))))
def fm(x): return '> 50' if math.isinf(x) else f'{x:.1f}'
def hits(sub):
    H = np.zeros((len(SEGS), len(G))); C = np.zeros_like(H)
    for (s, r), g in sub.groupby(['seg', 'r']):
        H[s, G.index(r)] += g.detected.sum(); C[s, G.index(r)] += len(g)
    return H, C
print('info', json.dumps(d['info']))
for form in ('mult', 'add'):
    for cnt in (1, 2, 3, 4):
        for sname, fr in SETS.items():
            fr = [round(x, 2) for x in fr]
            sub = df[(df.form == form) & (df['count'] == cnt) & (df.frac.round(2).isin(fr))]
            H, C = hits(sub)
            P = H.sum(0) / C.sum(0)
            rng = np.random.default_rng(20261125)
            bo = [rho_star(H[b].sum(0) / np.maximum(C[b].sum(0), 1)) for b in (rng.integers(0, 5, 5) for _ in range(2000))]
            lo, hi = np.quantile(bo, [0.025, 0.975], method='inverted_cdf')
            loso = [rho_star(np.delete(H, s, 0).sum(0) / np.delete(C, s, 0).sum(0)) for s in range(5)]
            ab = rho_star(H[:4].sum(0) / C[:4].sum(0)); cd = rho_star(H[4] / C[4])
            rs = rho_star(P)
            clean = df[(df.form == 'clean') & (df['count'] == cnt) & (df.frac.round(2).isin(fr))]
            print(f'\n=== {form} | {LAB[cnt]} | {sname}: trials/grid point {int(C.sum(0)[0])}')
            print(f'rho* {fm(rs)} (boot {fm(lo)}-{fm(hi)}; LOSO {fm(min(loso))}-{fm(max(loso))}; A/B {fm(ab)}; C/D {fm(cd)}); margin vs 10 % {rs/L10:.2f}, vs 50 % {rs/L50:.2f}')
            print('P(detect) ' + ' '.join(f'{g:g}:{p:.2f}' for g, p in zip(G, P)))
            print(f'clean-window false-alarm probability (floor): {clean.detected.mean():.2f}; windows with no cycle in them: {(clean.ncyc==0).mean():.2f}')
            # attacker's view
            sub2 = sub.copy(); sub2['t'] = np.where(sub2.detected, sub2.delay_d, sub2.window_d)
            sub2['err'] = np.minimum(sub2.r * 0.45 * sub2.t, 100)
            rows = []
            for r in (3, 5, 7, 10, 14, 20, 30, 50):
                x = sub2[sub2.r == r]; ea = x[x.detected].err
                rows.append(f'{r:g}: pass10 {(x.err>=10).mean():.2f} pass50 {(x.err>=50).mean():.2f} medErr@alarm {np.median(ea) if len(ea) else float("nan"):.0f}%')
            print('   ' + '\n   '.join(rows))
