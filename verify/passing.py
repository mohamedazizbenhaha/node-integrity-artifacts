"""Attacker's view from my own trial records (own_pairs_*.json, common-mode, pairs): P(pass E before alarm), error at alarm."""
import json, numpy as np
D=45.0/100  # delta in %/day
for form in ('add','mult'):
    recs=json.load(open(f'verify/own_pairs_{form}.json'))['recs']
    R=sorted({r[3] for r in recs}); print('==',form)
    for E in (10,50):
        row=[]
        for r in R:
            g=[x for x in recs if x[3]==r]
            ok=0
            for si,k,t0,rr,delay,win in g:
                t=win if np.isnan(delay) else delay; e=min(rr*D*t,100); ok+=e>=E
            row.append(round(ok/len(g),2))
        print(' P(pass',E,'%) at',R[8:],'->',row[8:])
    for r in (3,5,10,14,20,30,50):
        g=[x for x in recs if x[3]==r and not np.isnan(x[4])]
        e=[min(r*D*x[4],100) for x in g]
        print('  median err at alarm @',r,'delta: %.0f %% (n alarmed %d of 30)'%(np.median(e),len(g)))
# blind-detector bound: reading below fraction q of its level within window W
for q,lab in ((1/36.9,'level check threshold (3.62 log units)'),(0.0,'zero')):
    print(lab,': slowest ramp that removes 1-q of the reading in 14 d = %.1f delta ; in 11.4 d (AB730 median window) = %.1f delta'%((1-q)/(0.0045*14),(1-q)/(0.0045*11.4)))
