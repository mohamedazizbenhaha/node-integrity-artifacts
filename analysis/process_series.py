"""Characterise dataset 1 and write masked 10-minute-block series to data/processed/.
Run from the repository root:  python analysis/process_series.py"""
import sys; sys.path.insert(0, 'analysis')
from common import *
import json
offs = json.load(open(PROC + 'clock_offsets.json'))
evt = pd.read_csv(PROC + 'events.csv', parse_dates=['datetime_est'])

# mask windows (sheet days) per group -------------------------------------------------------
def windows(grp, lo, hi):
    e = evt[evt.group == grp].sort_values('sheet_day')
    W = []   # (start, end, reason)
    pol_days = e[e.type == 'polarisation_curve'].sheet_day.values
    for _, r in e.iterrows():
        d, ty = r.sheet_day, r.type
        if d < lo - 8 or d > hi + 8: continue
        a, b = d - r.mask_before_d, d + r.mask_after_d
        if ty in ('medium_replacement', 'substrate_change', 'n2_sparge', 'sampling', 'cells_online_on', 'cells_online_off'): continue
        if ty == 'resistor_change':
            near_pol = np.any(np.abs(pol_days - d) < 1.0) if len(pol_days) else False
            b = d + (0.5 if near_pol else 0.25)
        if ty == 'pump_event':
            txt = str(r.comment)
            if 'pump OFF' not in txt and not (r.value == 0): continue
            b = d + 0.1
        if ty == 'sludge_removal': b = d + 0.3
        if ty == 'setup_change': b = d + 0.1
        if ty == 'evaporation_dry': b = d + 0.5
        if ty == 'leak': b = d + (0.1 if grp.startswith('Flow') else 0.5)
        if ty == 'open_circuit':
            nxt = e[(e.sheet_day > d + 0.01) & e.type.isin(['resistor_change', 'cells_online_on', 'setup_change'])].sheet_day
            b = d + min(float(nxt.iloc[0] - d) if len(nxt) else 1.0, 6.0) + 0.1
        W.append((a, b, ty))
    off = e[e.type == 'cells_online_off'].sheet_day.values; on = e[e.type == 'cells_online_on'].sheet_day.values
    for d in off:
        nx = on[on > d]
        W.append((d, min(nx[0] if len(nx) else d + 1.0, d + 3.0) + 0.1, 'cells_offline'))
    return [w for w in W if w[1] >= lo and w[0] <= hi]

BREAKS = ['cathode_gde_replacement', 'reinoculation']  # unit-specific step in the response: new trend block
rows_sum = []
for s in SEGMENTS:
    d = load_segment(s); o = offs[s['seg']]['offset_d']
    if s['mode'] == 'flow':
        stages = ['1', '2', '3']
        d['Stage'] = d['Stage'].astype(str)
        base = d[d.Stage == '1'].reset_index(drop=True)
    else:
        base = d.reset_index(drop=True)
    t = base['Time.d'].values
    sheet_day = t + o
    # absolute time
    if 'DateTime' in base: dt = base['DateTime']
    else:
        t0 = pd.Timestamp('2013-03-06 13:51:26'); dt = pd.Series(t0 + pd.to_timedelta(sheet_day, unit='D'))
    # --- characterisation per unit
    for u in s['units']:
        for stg in (stages if s['mode'] == 'flow' else [None]):
            src = d[d.Stage == stg] if stg else d
            col = (u if s['mode'] == 'flow' else u)
            v = src[col + '.mV'] if s['mode'] == 'flow' else src[col + '.mV']
            an = src.get(col + '.An'); ca = src.get(col + '.Ca')
            tt = src['Time.d'].values; dtt = np.diff(tt) * 1440
            rows_sum.append(dict(segment=s['seg'], group=s['group'], unit=u + (stg or ''), n=len(v),
                start=str(dt.iloc[0]), end=str(dt.iloc[-1]), days=round(tt[-1] - tt[0], 2),
                step_min_median=round(float(np.median(dtt)), 2), n_gaps_gt20min=int((dtt > 20).sum()),
                max_gap_h=round(float(dtt.max() / 60), 2), mV_min=round(float(v.min()), 2), mV_median=round(float(v.median()), 2), mV_max=round(float(v.max()), 2),
                anode_potential=bool(an is not None and an.notna().mean() > 0.5), cathode_potential=bool(ca is not None and ca.notna().mean() > 0.5),
                frac_missing_mV=round(float(v.isna().mean()), 4)))
    # --- mask
    W = windows(s['sheet'], sheet_day.min(), sheet_day.max())
    mask = np.zeros(len(base), bool); reason = np.array([''] * len(base), dtype=object)
    for a, b, r in W:
        m = (sheet_day >= a) & (sheet_day <= b)
        reason[m & (reason == '')] = r; mask |= m
    gap = np.r_[False, np.diff(t) * 1440 > 20]            # data gap > 20 min: break and mask the first sample after
    mask |= gap; reason[gap & (reason == '')] = 'data_gap'
    # trend blocks: break at gaps > 1 day, GDE replacement, reinoculation, and at every segment boundary
    e = evt[evt.group == s['sheet']]
    brk_days = list(e[e.type.isin(BREAKS)].sheet_day.values)
    block = np.zeros(len(base), int)
    for bd in brk_days: block += (sheet_day > bd).astype(int)
    block += np.cumsum(np.r_[0, np.diff(t) > 1.0])
    # shared legitimate events in each block: medium replacement within the 10-min block
    # --- 10-minute blocks (mean of the 5-minute samples inside)
    bi = np.floor((t - t[0]) / (10 / 1440.0)).astype(int)
    out = {}
    def agg(x): return pd.Series(x).groupby(bi).mean().values
    ub = pd.Series(bi).drop_duplicates().values
    res = pd.DataFrame({'sheet_day': agg(sheet_day), 'datetime': pd.to_datetime(pd.Series(dt.values).astype('int64').groupby(bi).mean().values)})
    for u in s['units']:
        for stg in (stages if s['mode'] == 'flow' else [None]):
            src = d[d.Stage == stg].reset_index(drop=True) if stg else d
            assert len(src) == len(base)
            sfx = u + (stg or '')
            res['V_' + sfx] = agg(src[u + '.mV'].values)
            if src[u + '.An'].notna().mean() > 0.5: res['An_' + sfx] = agg(src[u + '.An'].values)
    res['masked'] = pd.Series(mask).groupby(bi).max().values.astype(int)
    res['mask_reason'] = pd.Series(reason).groupby(bi).agg(lambda x: next((r for r in x if r), '')).values
    res['block_id'] = pd.Series(block).groupby(bi).max().values
    # medium replacement (shared event) flag: block containing or following a replacement within 10 min
    mr = e[e.type == 'medium_replacement'].sheet_day.values
    res['medium_replacement'] = 0
    for m in mr:
        k = np.searchsorted(res['sheet_day'].values, m)
        if 0 < k < len(res) and abs(res['sheet_day'].values[k] - m) < 0.01: res.loc[k, 'medium_replacement'] = 1
    vc = [c for c in res.columns if c.startswith('V_') and (s['mode'] == 'batch' or c.endswith('1'))]
    res['active'] = (res[vc] > 5.0).all(axis=1).astype(int)   # every unit above 5 mV (batch cells fall to ~0 mV when the substrate is used up)
    res['n_samples_5min'] = pd.Series(bi).groupby(bi).size().values
    res.to_csv(PROC + f"series_{s['seg']}_10min.csv", index=False, float_format='%.5g')
    print(s['seg'], len(res), 'blocks, masked %.1f%%' % (100 * res.masked.mean()), res[res.masked == 1].mask_reason.value_counts().head(5).to_dict(), 'medium repl:', int(res.medium_replacement.sum()))
pd.DataFrame(rows_sum).to_csv(PROC + 'characterisation_dataset1.csv', index=False)
