import sys; sys.path.insert(0, 'analysis')
from common import *
import re, json
ev = pd.read_excel(R1 + '_Batch_Events_data.xlsx', sheet_name=None)
ev.update(pd.read_excel(R1 + '_Flow_Events_data.xlsx', sheet_name=None))

# ---- 1. clock offsets: sheet day = file Time.d + offset
offs = {}
for s in SEGMENTS:
    d = load_segment(s); e = ev[s['sheet']]
    tc = 'Batch.Days' if 'Batch.Days' in e else 'Flow.Days'
    if s['seg'] == 'FlowABC':
        e2 = e.dropna(subset=['DateTime'])
        sd = (e2['DateTime'] - d['DateTime'].iloc[0]).abs().idxmin()
        # sheet day at the file's first timestamp
        o = e2.loc[sd, tc] - (e2.loc[sd, 'DateTime'] - d['DateTime'].iloc[0]).total_seconds() / 86400 - d['Time.d'].iloc[0]
        sc = float('nan')
    else:
        col = s['units'][0] + '.mV'
        if s['mode'] == 'flow': d = d[d.Stage.astype(str) == '1']
        J = jumps(d['Time.d'], d[col])
        E = e.loc[e['New.Med.'] == 0, tc].values
        o, sc = best_offset(J, E)
        if s['seg'] == 'FlowDEF':  # medium-replacement jumps are ambiguous here (score 0.5 at -3.04); the four sharp
            # dips (pump stops / open circuit) all coincide with logged events at 77.94, and at -3.04 the file would
            # start inside the DI-water leak test while the data show a normal 180 mV MFC. 77.94 adopted.
            o, sc = 77.94, 1.0
    offs[s['seg']] = dict(offset_d=float(o), match=None if sc != sc else float(sc))
    print(s['seg'], round(o, 3), sc)
json.dump(offs, open(PROC + 'clock_offsets.json', 'w'), indent=1)

# absolute time of sheet day 0 for batch sheets (from segments that carry DateTime)
t0 = {}
for sh in ('Batch_AB', 'Batch_CD'):
    est = []
    for s in SEGMENTS:
        if s['sheet'] != sh or s['seg'] == 'ABRext': continue
        d = load_segment(s)
        est.append(d['DateTime'].iloc[0] - pd.Timedelta(days=d['Time.d'].iloc[0] + offs[s['seg']]['offset_d']))
    est = pd.Series(est); t0[sh] = est.iloc[0] + (est - est.iloc[0]).median()
    print(sh, 'sheet day 0 =', t0[sh], 'spread of estimates (h):', ((est - est.median()).abs().max().total_seconds() / 3600).__round__(1))
for sh in ('Flow_ABC', 'Flow_DEF'):
    if sh == 'Flow_ABC':
        t0[sh] = None
    else:
        s = [x for x in SEGMENTS if x['sheet'] == sh][0]; d = load_segment(s)
        t0[sh] = d['DateTime'].iloc[0] - pd.Timedelta(days=d['Time.d'].iloc[0] + offs[s['seg']]['offset_d'])

# ---- 2. event table
KW = [  # (type, regex on comment, mask_after_d)
 ('logger_crash', r'crash|unplug|new log file|datalogger disconnect|logger (stop|off|fail)|picolog|file started|NI logger|switching to NI', 0.5),
 ('power_cut', r'power (off|cut|shut|down|failure)|shut ?down|electric|power back|power on|power off|mains', 1.0),
 ('leak', r'leak|spill|overflow|burst', 0.5),
 ('pump_problem', r'pump (stop|fail|block|off|tubing)|blocked|air in|bubble|tubing (replac|changed)|non-return', 0.5),
 ('evaporation_dry', r'evaporat|run dry|ran dry|dried', 1.0),
 ('cells_moved_or_rewired', r'moved into|new box|migrated|loose connection|connection fixed|channel|rewired|swapped', 1.0),
]
rows = []
def add(sh, day, typ, val, txt, ma, mb=0.0, brk=0, scope='both'):
    rows.append(dict(group=sh, sheet_day=day, type=typ, value=val, comment=txt, mask_before_d=mb, mask_after_d=ma, trend_break=brk, scope=scope))
for sh, e in ev.items():
    tc = 'Batch.Days' if 'Batch.Days' in e else 'Flow.Days'
    pr = sh in ('Flow_ABC', 'Flow_DEF')
    rexcols = [c for c in e.columns if c.endswith('Rex') and c != 'PC.Rex.']
    for _, r in e.iterrows():
        day = r[tc]; txt = '' if pd.isna(r['Comments']) else str(r['Comments'])
        z = lambda c: (c in e.columns) and (r.get(c) == 0)
        if z('New.Med.'):
            add(sh, day, 'medium_replacement', r['Med.Conc'], f"{r.get('Med.Type')}; {txt}".strip('; '), 0.0)
        if z('Sub.Change.'): add(sh, day, 'substrate_change', r.get('Med.Type'), txt, 0.0)
        if z('Reinoc.'): add(sh, day, 'reinoculation', np.nan, txt, 1.0, brk=1)
        if z('Rex.Change.'):
            v = [r[c] for c in rexcols if pd.notna(r[c])]
            add(sh, day, 'resistor_change', v[0] if v else np.nan, txt, 1.0, brk=1)
        if z('OCP.'): add(sh, day, 'open_circuit', np.nan, txt, 1.0)
        if z('Pol.Curve.'): add(sh, day, 'polarisation_curve', np.nan, txt, 1.0)
        if z('PC.Rex.'): add(sh, day, 'polarisation_step', np.nan, txt, 0.5)
        if z('GDE.Rep.'): add(sh, day, 'cathode_gde_replacement', np.nan, txt, 3.0, brk=1)
        if z('RE.Rep.'): add(sh, day, 'reference_electrode_replacement', np.nan, txt, 1.0)
        if z('Setup.Change.'): add(sh, day, 'setup_change', np.nan, txt, 0.5)
        if z('Op.Change'): add(sh, day, 'operation_mode_change', r.get('Op.Mode'), txt, 0.5)
        if z('Pump.Event.'): add(sh, day, 'pump_event', r.get('RPM'), f"pump {r.get('Pump.On.')}; {txt}".strip('; '), 0.25)
        if z('Leak.Fix.'): add(sh, day, 'leak', np.nan, txt, 0.5)
        if z('Emptied.Waste.Bottle.'): add(sh, day, 'waste_bottle_emptied', np.nan, txt, 0.1)
        if z('Sludge.Removal.'): add(sh, day, 'sludge_removal', np.nan, txt, 1.0)
        if z('Analysis.') or z('EIS') or z('LSV') or z('CV'): add(sh, day, 'electrochemical_analysis', np.nan, txt, 0.5)
        if z('N2.Sparge.'): add(sh, day, 'n2_sparge', np.nan, txt, 0.0)
        if z('Med.Samp.') or z('Cell.Samp.'): add(sh, day, 'sampling', np.nan, txt, 0.0)
        co = r.get('Cells.Online.')
        if isinstance(co, str): add(sh, day, 'cells_online_' + co.lower(), np.nan, txt, 0.0)
        for typ, rx, ma in KW:
            if txt and re.search(rx, txt, re.I): add(sh, day, typ, np.nan, txt, ma)
evt = pd.DataFrame(rows).sort_values(['group', 'sheet_day']).reset_index(drop=True)
# datetime estimate
def dt_est(g, day):
    if g == 'Flow_ABC':
        e = ev['Flow_ABC'].dropna(subset=['DateTime']).sort_values('Flow.Days')
        return pd.to_datetime(np.interp(day, e['Flow.Days'], e['DateTime'].astype('int64')))
    return t0[g] + pd.Timedelta(days=float(day))
evt['datetime_est'] = [dt_est(g, d) for g, d in zip(evt.group, evt.sheet_day)]
evt.insert(0, 'event_id', range(len(evt)))
evt.to_csv(PROC + 'events.csv', index=False)
print(evt.groupby(['group', 'type']).size().unstack(0).fillna(0).astype(int).to_string())
