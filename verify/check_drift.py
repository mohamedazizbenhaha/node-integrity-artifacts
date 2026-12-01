"""Independent check 1b: unshared drift (cycle-peak slopes of log A/B, pooled) and flow within-run wander.
Own implementation from data/processed series (cycle definition as in the notes: first 1.5 d after each logged medium
replacement, rolling 1-h median, max; drop cycles <12 h, >20 % masked, peak <5 mV; blocks >=8 cycles and >=15 d)."""
import numpy as np, pandas as pd
P='data/processed/'
rng=np.random.default_rng(1)
def ols(x,y):
    xm=x.mean(); b=((x-xm)*(y-y.mean())).sum()/((x-xm)**2).sum(); r=y-y.mean()-b*(x-xm)
    return b,r
rows=[]
for seg,units in [('AB219',['BA','BB']),('AB328',['BA','BB']),('AB730',['BA','BB']),('ABRext',['BA','BB']),('CD',['BC','BD'])]:
    d=pd.read_csv(P+f'series_{seg}_10min.csv')
    ev=np.flatnonzero(d.medium_replacement.values==1)
    V={u:d['V_'+u].rolling(6,center=True,min_periods=3).median().to_numpy() for u in units}
    cyc=[]
    for a,b in zip(ev[:-1],ev[1:]):
        n=b-a
        if n<72 or d.masked.values[a:b].mean()>0.2: continue
        w=slice(a,a+min(n,216)); pk=[np.nanmax(V[u][w]) for u in units]
        if min(pk)<5: continue
        cyc.append((d.sheet_day.values[a],int(d.block_id.values[a]),*pk))
    c=pd.DataFrame(cyc,columns=['day','block','p1','p2'])
    for blk,g in c.groupby('block'):
        span=g.day.max()-g.day.min()
        if len(g)<8 or span<15: continue
        x=g.day.values; y=np.log(g.p1.values)-np.log(g.p2.values)
        b,r=ols(x,y)
        # analytic OLS se and a bootstrap-over-cycles se
        se_an=np.sqrt((r**2).sum()/(len(x)-2)/((x-x.mean())**2).sum())
        bs=[ols(x[k],y[k])[0] for k in (rng.integers(0,len(x),len(x)) for _ in range(2000)) if np.ptp(x[k])>0]
        rows.append((seg,blk,len(g),round(span,1),100*b,100*se_an,100*np.std(bs),100*r.std(ddof=2)))
R=pd.DataFrame(rows,columns=['seg','block','cycles','span','slope','se_ols','se_boot','resid_sd']); print(R.round(3).to_string())
ref=pd.read_csv(P+'drift_slopes.csv'); ref=ref[ref.method=='cycle peak']
print('max |slope diff| vs repo table (%/day):',np.abs(R.slope.values-ref.slope_logratio_pct_day.values).max())
s=R.slope.values; fac=np.sqrt(2)
for lab,se in (('bootstrap se (repo choice)',R.se_boot.values),('analytic OLS se',R.se_ols.values)):
    raw=np.sqrt(np.mean(s**2))/fac; cor=np.sqrt(max(np.mean(s**2)-np.mean(se**2),0))/fac
    print(f'pooled sigma_delta uncorrected {raw:.3f} corrected {cor:.3f} %/day ({cor/0.45:.2f} delta) using {lab}')
# interval by bootstrap over blocks
def est(i,se):
    return np.sqrt(max(np.mean(s[i]**2)-np.mean(se[i]**2),0))/fac
bs=[est(rng.integers(0,len(s),len(s)),R.se_boot.values) for _ in range(4000)]
print('bootstrap-over-blocks 95% interval (corrected):',np.percentile(bs,[2.5,97.5]).round(3))
# robustness: leave one block out, and AB-only independent-cell view (the 6 AB blocks are 1 cell pair)
for i in range(len(s)):
    m=np.arange(len(s))!=i
    print('leave out',R.seg[i],R.block[i],': corrected',round(np.sqrt(max(np.mean(s[m]**2)-np.mean(R.se_boot.values[m]**2),0))/fac,3))
# median |slope| and signed mean: is the rms dominated by sign scatter?
print('signed mean slope',s.mean().round(3),'median |slope|',np.median(np.abs(s)).round(3))

# wander: within clean flow run sd of the log-ratio to peer median, per stage, pooled over runs and units
def clean_runs(d,minb):
    ok=(d.masked.values==0); out=[];st=None
    for i,o in enumerate(ok):
        if o and st is None: st=i
        if (not o or i==len(ok)-1) and st is not None:
            e=i if not o else i+1
            if e-st>=minb and d.block_id.values[st]==d.block_id.values[e-1]: out.append((st,e))
            st=None
    return out
print('\nwander (sd of log-ratio to peer median about run median, %), within clean runs >=12 h')
for seg,units in [('FlowABC','ABC'),('FlowDEF','DEF')]:
    d=pd.read_csv(P+f'series_{seg}_10min.csv')
    for stg in '123':
        cols=[f'V_{u}{stg}' for u in units]; w10=[];w60=[];nr=0
        for s0,e0 in clean_runs(d,72):
            sub=d.iloc[s0:e0]
            if (sub[cols]<5).any().any(): continue
            L=np.log(sub[cols].values); nr+=1
            for i in range(3):
                oth=[j for j in range(3) if j!=i]; c=L[:,i]-np.median(L[:,oth],axis=1)
                w10.append(c-np.median(c))
                h=pd.Series(c).groupby(np.arange(len(c))//6).median().values; w60.append(h-np.median(c))
        a=np.concatenate(w10); b=np.concatenate(w60)
        print(seg,'stage',stg,'runs',nr,'sd10 %.1f  sd60 %.1f'%(100*a.std(),100*b.std()))
