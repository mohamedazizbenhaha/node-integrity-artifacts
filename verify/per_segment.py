"""Per-segment detection and leave-one-segment-out rho* from the repo's saved trial records (read only)."""
import json, numpy as np, pandas as pd, sys
sys.path.insert(0,'verify'); import own_pipeline as O
names=['AB219','AB328','AB730','ABRext','CD']
def tab(recs,det):
    df=pd.DataFrame(recs); df=df[(df.detector==det)&(df.a1==-1)]
    H=np.zeros((5,len(O.RATIOS))); C=np.zeros_like(H)
    for (s,r),g in df.groupby(['seg','a2']): H[s,O.RATIOS.index(r)]+=g.detected.sum(); C[s,O.RATIOS.index(r)]+=len(g)
    return H,C,df
for form,fe,fr in (('mult','real_ext_pairs_mult','real_range_pairs_mult'),('add','real_ext_pairs','real_range_pairs_add')):
    for det,f in (('common',fe),('level',fr)):
        recs=json.load(open(f'sim/out/{f}.json'))['records']; H,C,df=tab(recs,det)
        print(f'== {form} {det}: per-segment P at',[O.RATIOS[i] for i in (5,8,9,10,11)],'(6 trials each)')
        for s in range(5): print('  ',names[s],[round(H[s,i]/C[s,i],2) for i in (5,8,9,10,11)])
        P=H.sum(0)/C.sum(0); print('  pooled rho*',round(O.rho_star(O.RATIOS,P),2))
        for s in range(5):
            m=np.arange(5)!=s; Pm=H[m].sum(0)/C[m].sum(0); print('  leave out',names[s],'rho*',round(O.rho_star(O.RATIOS,Pm),2))
        w=df.groupby('seg').window_d.agg(['min','median','max']).round(1); print('  windows (d) by segment:\n',w.to_string())
