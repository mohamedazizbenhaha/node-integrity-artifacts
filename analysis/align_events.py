import sys,os; sys.path.append(os.path.join(os.environ['APPDATA'],'Python','Python312','site-packages'))
import pandas as pd, numpy as np
R='data/raw/ncl_mfc_recalibration_11674137/'
ev={s:d for s,d in pd.read_excel(R+'_Batch_Events_data.xlsx',sheet_name=None).items()}
def jumps(t,v):
    # upward jump: v rises by >5 mV (or 30%) between consecutive samples within 15 min
    v=np.asarray(v,float); t=np.asarray(t)
    dv=v[3:]-v[:-3]
    idx=np.where((dv>5)&(dv>0.5*np.abs(v[:-3])))[0]
    # merge
    out=[]
    for i in idx:
        if not out or t[i]-out[-1]>0.05: out.append(t[i])
    return np.array(out)
cases=[('Batch_AB_136d_GGA_data_export.csv','Batch_AB',136),('Batch_AB_219d_GGA_data_export.csv','Batch_AB',219),
('Batch_AB_328d_GGA_data_export.csv','Batch_AB',328),('Batch_AB_730d_GGA_data_export.csv','Batch_AB',730),
('Batch_AB_792d_G+GA+GGA_data_export.csv','Batch_AB',792),('Batch_CD_56d_G+GA+GGA_data_export.csv','Batch_CD',0),('Rext_data_export.csv','Batch_AB',428)]
for f,s,N in cases:
    d=pd.read_csv(R+f); col=[c for c in d.columns if c.endswith('.mV') and not c.startswith('R_')][0]
    J=jumps(d['Time.d'],d[col])
    e=ev[s]; E=e.loc[e['New.Med.']==0,'Batch.Days'].values
    best=None
    for o in np.arange(N-6,N+6,0.002):
        dist=np.abs(J[:,None]+o-E[None,:]).min(1)
        sc=np.median(dist)+0.2*np.mean(dist>0.1)
        if best is None or sc<best[0]: best=(sc,o,np.median(dist),np.mean(dist<0.05))
    print(f,'nJ',len(J),'o=%.3f'%best[1],'median dist %.4f'%best[2],'frac<0.05 d: %.2f'%best[3])
