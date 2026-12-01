"""Shared helpers. Scripts are run from the repository root as:  python analysis/<script>.py
(-I: isolated mode, nothing in data/ can be imported; the user site is re-added for pandas' dependencies)."""
import sys, os
sys.path.append(os.path.join(os.environ.get('APPDATA', ''), 'Python', 'Python312', 'site-packages'))
import numpy as np, pandas as pd
R1 = 'data/raw/ncl_mfc_recalibration_11674137/'
R2 = 'data/raw/ncl_mfc_toxicity_154300-94/'
PROC = 'data/processed/'

# segment table: file, event sheet, units (voltage columns), group name
SEGMENTS = [
 dict(seg='AB136', file='Batch_AB_136d_GGA_data_export.csv', sheet='Batch_AB', units=['BA','BB'], group='batch_AB', mode='batch'),
 dict(seg='AB219', file='Batch_AB_219d_GGA_data_export.csv', sheet='Batch_AB', units=['BA','BB'], group='batch_AB', mode='batch'),
 dict(seg='AB328', file='Batch_AB_328d_GGA_data_export.csv', sheet='Batch_AB', units=['BA','BB'], group='batch_AB', mode='batch'),
 dict(seg='AB730', file='Batch_AB_730d_GGA_data_export.csv', sheet='Batch_AB', units=['BA','BB'], group='batch_AB', mode='batch'),
 dict(seg='AB792', file='Batch_AB_792d_G+GA+GGA_data_export.csv', sheet='Batch_AB', units=['BA','BB'], group='batch_AB', mode='batch'),
 dict(seg='ABRext', file='Rext_data_export.csv', sheet='Batch_AB', units=['BA','BB'], group='batch_AB', mode='batch'),
 dict(seg='CD', file='Batch_CD_56d_G+GA+GGA_data_export.csv', sheet='Batch_CD', units=['BC','BD'], group='batch_CD', mode='batch'),
 dict(seg='FlowABC', file='Flow_ABC_728d_GGA_data_export.csv', sheet='Flow_ABC', units=['A','B','C'], group='flow_ABC', mode='flow'),
 dict(seg='FlowDEF', file='Flow_DEF_67d_GGA_data_export.csv', sheet='Flow_DEF', units=['D','E','F'], group='flow_DEF', mode='flow'),
]

def load_segment(s):
    d = pd.read_csv(R1 + s['file'])
    if 'DateTime' in d: d['DateTime'] = pd.to_datetime(d['DateTime'])
    return d

def jumps(t, v, thr=5.0):
    v = np.asarray(v, float); t = np.asarray(t, float)
    dv = v[3:] - v[:-3]
    idx = np.where((dv > thr) & (dv > 0.5 * np.abs(v[:-3])))[0]
    out = []
    for i in idx:
        if not out or t[i] - out[-1] > 0.05: out.append(t[i])
    return np.array(out)

def best_offset(J, E, cand_n=3):
    """offset o such that file time + o = event-sheet time, scored by share of voltage jumps within 0.03 d of a
    medium-replacement event; candidates = sheet event minus first jumps."""
    E = np.sort(E)
    best = None
    for j in range(min(cand_n, len(J))):
        for k in range(len(E)):
            o = E[k] - J[j]
            d = np.abs(np.subtract.outer(J + o, E)).min(1)
            sc = np.mean(d < 0.03)
            if best is None or sc > best[0]: best = (sc, o)
    return best[1], best[0]
