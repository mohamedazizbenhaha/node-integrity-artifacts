"""Independent re-implementation (own code, written from the real-data protocol and margin-results.md; sim/ code
was read first for the ambiguous details, nothing imported from sim/). Common-mode test, level check, zero check.
Usage: python verify/own_pipeline.py [pairs|triplets] [add|mult|both]"""
import sys, json
import numpy as np, pandas as pd

P = 'data/processed/'
DELTA = 0.0045
BLK = 10 / 1440
AL = 1 - np.exp(-BLK / 1.0)
BE = 1 - np.exp(-BLK / 3.0)
RATIOS = [0.25, 0.5, 1, 1.5, 2, 3, 5, 7, 10, 14, 20, 30, 40, 50]
SEED = 20261125
TARGET = 1 / 30
ONSETS = (0.1, 0.3, 0.5)


def load(name, stage=None):
    df = pd.read_csv(P + f'series_{name}_10min.csv')
    if name == 'ABRext':
        df = df[pd.to_datetime(df.datetime) >= pd.Timestamp('2014-04-10')]
    cols = [c for c in df.columns if c.startswith('V_') and (stage is None or c.endswith(str(stage)))]
    V = df[cols].to_numpy(float).T
    use = (df.masked.to_numpy() == 0) & np.all(V > 5.0, axis=0) & np.all(np.isfinite(V), axis=0)
    return dict(name=name if stage is None else f'{name}-s{stage}', V=V[:, use] / 1000,
                t=df.sheet_day.to_numpy(float)[use], blk=df.block_id.to_numpy(int)[use])


def split(s):
    n = s['t'].size
    h = n // 2
    te = int(round(0.6 * h))
    i = np.arange(n)
    return dict(train=i < te, calib=(i >= te) & (i < h), test=i >= h, cs=te, ts=h)


def runs(b):
    c = np.flatnonzero(np.diff(b) != 0) + 1
    st = np.r_[0, c]
    en = np.r_[c, b.size]
    return list(zip(st, en))


def holt(r):
    out = np.zeros_like(r)
    L = r[:, 0].copy()
    T = np.zeros_like(L)
    for t in range(1, r.shape[1]):
        f = L + T
        e = r[:, t] - f
        out[:, t] = e
        Ln = f + AL * e
        T = T + BE * (Ln - L - T)
        L = Ln
    return out


def holt_runs(r, blk):
    out = np.zeros_like(r)
    for a, b in runs(blk):
        out[:, a:b] = holt(r[:, a:b])
    return out


def cusum(s, h, k=0.5):
    gp = np.zeros(s.shape[0])
    gn = np.zeros(s.shape[0])
    out = np.zeros(s.shape, bool)
    for t in range(s.shape[1]):
        gp = np.maximum(0, gp + s[:, t] - k)
        gn = np.maximum(0, gn - s[:, t] - k)
        a = (gp > h) | (gn > h)
        out[:, t] = a
        gp[a] = 0
        gn[a] = 0
    return out


def shew(s, h):
    ab = s > h
    out = np.zeros(s.shape, bool)
    out[:, 1:] = ab[:, 1:] & ~ab[:, :-1]
    out[:, 0] = ab[:, 0]
    return out


def alarms(stat, h, kind, blk, start):
    """stat (S, nb); sums restart at every trend break and at `start`."""
    out = np.zeros(stat.shape, bool)
    for a, b in runs(blk):
        a2 = max(a, start)
        if a2 >= b:
            continue
        out[:, a2:b] = cusum(stat[:, a2:b], h) if kind == 'cusum' else shew(stat[:, a2:b], h)
    return out


def cm_raw(V, blk):
    """V (S, n, nb) -> Holt innovations of log y_i - median over peers of log y_j."""
    ly = np.log(np.clip(V, 1e-4, None))
    out = np.zeros_like(V)
    n = V.shape[1]
    for i in range(n):
        oth = [j for j in range(n) if j != i]
        out[:, i] = holt_runs(ly[:, i] - np.median(ly[:, oth], axis=1), blk)
    return out


def robust_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def scale_cm(seg, sp):
    raw = cm_raw(seg['V'][None], seg['blk'])[0]
    tr = sp['train'].copy()
    tr[:min(int(0.1 * sp['train'].sum()), 144)] = False
    return (np.median(raw[:, tr], axis=1)[:, None],
            np.array([robust_sd(raw[i, tr]) for i in range(raw.shape[0])])[:, None] + 1e-12)


def lvl_raw(V, vref):
    return np.abs(np.log(np.clip(V, 1e-4, None)) - np.log(vref)[None, :, None])


def alarm_all(st, h, kind, s, start):
    return np.stack([alarms(st[:, i], h, kind, s['blk'], start) for i in range(st.shape[1])], axis=1)


def calibrate(items, kind, lo, hi, iters):
    udc = sum(sp['calib'].sum() * BLK * s['V'].shape[0] for s, sp, _ in items)

    def rate(h):
        n = 0
        for s, sp, st in items:
            a = alarm_all(st[None], h, kind, s, sp['cs'])[0]
            n += int((a & sp['calib'][None]).sum())
        return n / udc
    lo, hi = np.log(lo), np.log(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rate(np.exp(mid)) > TARGET:
            lo = mid
        else:
            hi = mid
    return float(np.exp(hi))


def heldout(items, h, kind):
    n = 0
    ud = 0
    for s, sp, st in items:
        a = alarm_all(st[None], h, kind, s, sp['ts'])[0]
        n += int((a & sp['test'][None]).sum())
        ud += sp['test'].sum() * BLK * s['V'].shape[0]
    return int(n), float(ud), float(n / ud)


def rho_star(r, Pv, tg=0.9):
    r = np.asarray(r, float)
    Pv = np.asarray(Pv, float)
    ok = np.flatnonzero(Pv >= tg)
    if ok.size == 0:
        return float('inf')
    i = ok[0]
    if i == 0:
        return float(r[0])
    f = (tg - Pv[i - 1]) / (Pv[i] - Pv[i - 1])
    return float(np.exp(np.log(r[i - 1]) + f * (np.log(r[i]) - np.log(r[i - 1]))))


def attacked(seg, k, t0, sgn, r, form, vref):
    V = seg['V'].copy()
    d = np.clip(seg['t'] - t0, 0, None)
    if form == 'add':
        V[k] = V[k] + sgn * r * DELTA * vref * d
    else:
        V[k] = V[k] * np.maximum(1 + sgn * r * DELTA * d, 1e-6)
    return V


def run(group, form, sgn=-1):
    segs = ([load(n) for n in ['AB219', 'AB328', 'AB730', 'ABRext', 'CD']] if group == 'pairs'
            else [load(n, s) for n in ['FlowABC', 'FlowDEF'] for s in (1, 2, 3)])
    segs = [s for s in segs if s['t'].size * BLK >= 10.0]
    sps = [split(s) for s in segs]
    vrefs = [np.median(s['V'][:, sp['train']], axis=1) for s, sp in zip(segs, sps)]
    sc = [scale_cm(s, sp) for s, sp in zip(segs, sps)]
    cm_clean = [(cm_raw(s['V'][None], s['blk'])[0] - m) / sd for s, (m, sd) in zip(segs, sc)]
    lv_clean = [lvl_raw(s['V'][None], v)[0] for s, v in zip(segs, vrefs)]
    out = {}
    out['segments'] = [(s['name'], round(s['t'].size * BLK, 1)) for s in segs]
    out['calib_unit_days'] = float(sum(sp['calib'].sum() * BLK * s['V'].shape[0] for s, sp in zip(segs, sps)))
    h_cm = calibrate(list(zip(segs, sps, cm_clean)), 'cusum', 1e-3, 1e7, 40)
    h_lv = calibrate(list(zip(segs, sps, lv_clean)), 'shewhart', 1e-4, 10.0, 50)
    out['h_common'] = h_cm
    out['h_level'] = h_lv
    out['FA_common'] = heldout(list(zip(segs, sps, cm_clean)), h_cm, 'cusum')
    out['FA_level'] = heldout(list(zip(segs, sps, lv_clean)), h_lv, 'shewhart')
    pair = group == 'pairs'
    nseg = len(segs)
    hits = {d: np.zeros((nseg, len(RATIOS))) for d in ('common', 'level', 'zero')}
    cnt = np.zeros((nseg, len(RATIOS)))
    recs = []
    for si, (s, sp, vref, (m, sd)) in enumerate(zip(segs, sps, vrefs, sc)):
        n = s['V'].shape[0]
        for k in range(n):
            for f in ONSETS:
                t0 = float(s['t'][sp['ts']] + f * (s['t'][-1] - s['t'][sp['ts']]))
                we = min(t0 + 14, s['t'][-1])
                w = (s['t'] >= t0) & (s['t'] <= we)
                Vb = np.stack([attacked(s, k, t0, sgn, r, form, vref[k]) for r in RATIOS])
                cm = (cm_raw(Vb, s['blk']) - m[None]) / sd[None]
                lv = lvl_raw(Vb, vref)
                for d, st, kind, h in (('common', cm, 'cusum', h_cm), ('level', lv, 'shewhart', h_lv)):
                    a = alarm_all(st, h, kind, s, sp['ts'])[:, :, w]
                    ap = a.any(axis=1) if pair else a[:, k]
                    hits[d][si] += ap.any(axis=1)
                    if d == 'common':
                        for j, r in enumerate(RATIOS):
                            fi = np.flatnonzero(ap[j])
                            recs.append((si, k, t0, r, float(s['t'][w][fi[0]] - t0) if fi.size else float('nan'), we - t0))
                zz = (Vb <= 0)[:, :, w].any(axis=2)
                zz = zz.any(axis=1) if pair else zz[:, k]
                hits['zero'][si] += zz
                cnt[si] += 1
    rng = np.random.default_rng(SEED)
    for d in hits:
        Pv = hits[d].sum(0) / cnt.sum(0)
        bo = []
        for _ in range(2000):
            b = rng.integers(0, nseg, nseg)
            bo.append(rho_star(RATIOS, hits[d][b].sum(0) / np.maximum(cnt[b].sum(0), 1)))
        ci = np.quantile(bo, [0.025, 0.975], method='inverted_cdf')
        out[d] = dict(P=Pv.round(3).tolist(), rho=rho_star(RATIOS, Pv), ci=ci.tolist())
    out['recs'] = recs
    return out


if __name__ == '__main__':
    group = sys.argv[1] if len(sys.argv) > 1 else 'pairs'
    forms = ['add', 'mult'] if len(sys.argv) < 3 or sys.argv[2] == 'both' else [sys.argv[2]]
    for form in forms:
        o = run(group, form)
        json.dump(o, open(f'verify/own_{group}_{form}.json', 'w'), default=float)
        o.pop('recs')
        print(group, form, json.dumps(o, default=float), flush=True)
