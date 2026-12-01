import sys,os; sys.path.append(os.path.join(os.environ['APPDATA'],'Python','Python312','site-packages'))
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='data/raw/ncl_mfc_recalibration_11674137/'
out=sys.argv[1]
fs=[f for f in sorted(os.listdir(R)) if f.endswith('.csv')]
fig,ax=plt.subplots(len(fs),1,figsize=(16,2.6*len(fs)))
for a,f in zip(ax,fs):
    d=pd.read_csv(R+f)
    if 'Stage' in d: d=d[d.Stage.astype(str)=='1']
    for c in [c for c in d.columns if c.endswith('.mV') and not c.startswith('R_')]:
        a.plot(d['Time.d'],d[c],lw=.4,label=c)
    a.set_title(f,fontsize=8); a.legend(fontsize=6,loc='upper right'); a.set_yscale('symlog',linthresh=10)
plt.tight_layout(); plt.savefig(out,dpi=70)
