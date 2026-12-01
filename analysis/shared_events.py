"""Part C: real legitimate shared events (dataset 2).  python analysis/shared_events.py"""
import sys; sys.path.insert(0, 'analysis')
from common import *
ev = pd.read_csv(R2 + '4NPEventStatus.txt', sep='\t').set_index('Stage')
LAB = {'LoBOD': 'BOD decrease (LoBOD, mg/L of medium BOD)', '4NP': '4-nitrophenol toxic shock (mg/L)', 'SubInh': 'substrate inhibition (mg/L COD)', 'BODInc': 'BOD increase (mg/L)'}
rows = []
for n in LAB:
    s = pd.read_csv(R2 + f'{n}Summary.txt', sep='\t'); s['Stage'] = s.Stage.astype(str)
    for lvl, g0 in s.groupby(n):
        for stg in '123':
            g = g0[g0.Stage == stg].sort_values('Time.h'); t = g['Time.h'].values
            a, b = ev.loc[int(stg), 'Time.h.s'], ev.loc[int(stg), 'Time.h.e']
            base = g.loc[(t >= 0.2) & (t <= a - 0.1), ['A', 'B', 'C']].mean().values
            end = g.loc[(t >= b - 0.3) & (t <= b), ['A', 'B', 'C']].mean().values
            tmin = g.loc[(t >= a) & (t <= b + 1.0), ['A', 'B', 'C']].min().values
            # replicate B of the summary files is flat (~1.0) in every event and 0 in the first level: unusable, A and C only
            ok = (base[[0, 2]] > 0.05).all() and (end[[0, 2]] > 0.05).all()
            r = np.where(np.array([True, False, True]) & ok, end / np.where(base > 0, base, np.nan), np.nan)
            la, lc = np.log(r[0]), np.log(r[2])
            rows.append(dict(event_type=LAB[n], key=n, level_mg_L=lvl, stage=int(stg), window_start_h=round(a, 2), window_end_h=round(b, 2),
                             base_A=base[0], base_C=base[2], end_A=end[0], end_C=end[2], ratio_A=r[0], ratio_C=r[2],
                             A_C_log_ratio_jump_pct=100 * abs(la - lc) if ok else np.nan,
                             both_move_same_way=bool(np.sign(la) == np.sign(lc)) if ok else np.nan,
                             shared_move_pct=100 * abs(0.5 * (la + lc)) if ok else np.nan))
T = pd.DataFrame(rows); T.to_csv(PROC + 'shared_events_toxicity.csv', index=False, float_format='%.4g')
pd.set_option('display.width', 250)
print(T[['key','level_mg_L','stage','ratio_A','ratio_C','A_C_log_ratio_jump_pct','shared_move_pct']].round(2).to_string())
# raw workbook: full 5.8-day series with the one medium step (600 -> 2000 mg/L at 3.07 d)
d = pd.read_excel(R2 + 'BOD_increase_data.xlsx', sheet_name='Data_MFCs'); d['Stage'] = d.Stage.astype(str)
out = None
for stg in '123':
    g = d[d.Stage == stg].sort_values('Time.d').reset_index(drop=True)
    bi = np.floor((g['Time.d'] - g['Time.d'].iloc[0]) / (10 / 1440)).astype(int)
    h = pd.DataFrame({'day': g['Time.d'].groupby(bi).mean()})
    for u in 'ABC':
        h['V_' + u + stg] = g[u + '.mV'].groupby(bi).mean()
        h['An_' + u + stg] = g[u + '.An'].groupby(bi).mean()
    out = h if out is None else out.merge(h.drop(columns='day'), left_index=True, right_index=True)
out['medium_replacement'] = 0
for m in (0.030556, 3.072222): out.loc[(out.day - m).abs().idxmin(), 'medium_replacement'] = 1
out['masked'] = 0
for a, b in [(0.81, 0.90), (3.06, 3.13), (5.80, 6.0)]: out.loc[(out.day >= a) & (out.day <= b), 'masked'] = 1   # pump off / sludge flush / end
out.to_csv(PROC + 'series_Toxicity_BODincrease_10min.csv', index=False, float_format='%.5g')
print(len(out), 'blocks', out.day.min(), out.day.max(), 'masked', out.masked.mean())
