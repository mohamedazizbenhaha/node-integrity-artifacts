import sys; sys.path.insert(0,'analysis')
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out=sys.argv[1]
fig,ax=plt.subplots(4,1,figsize=(16,12))
for a,(seg,u) in zip(ax,[('FlowABC','ABC'),('FlowDEF','DEF'),('AB328','BA BB'.split()),('CD','BC BD'.split())]):
    d=pd.read_csv(PROC+f'series_{seg}_10min.csv')
    for k in (list(u) if seg.startswith('Flow') else u):
        c='V_'+k+('1' if seg.startswith('Flow') else '')
        a.plot(d.sheet_day,d[c],lw=.5,label=c)
    m=d.masked==1
    a.fill_between(d.sheet_day,0,d.filter(like='V_').max().max(),where=m,color='r',alpha=.15,lw=0)
    a.set_title(seg); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(out,dpi=65)
