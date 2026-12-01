import sys,os; sys.path.append(os.path.join(os.environ['APPDATA'],'Python','Python312','site-packages'))
exec(open('analysis/align_events.py').read().split("cases=")[0])
def score(J,E,o):
    d=np.abs(np.subtract.outer(J+o,E)).min(1); return np.mean(d<0.03),np.median(d)
for f,s in [('Batch_CD_56d_G+GA+GGA_data_export.csv','Batch_CD'),('Rext_data_export.csv','Batch_AB'),('Batch_AB_792d_G+GA+GGA_data_export.csv','Batch_AB')]:
    d=pd.read_csv(R+f); col=[c for c in d.columns if c.endswith('.mV') and not c.startswith('R_')][0]
    J=jumps(d['Time.d'],d[col]); e=ev[s]; E=np.sort(e.loc[e['New.Med.']==0,'Batch.Days'].values)
    cands=[(score(J,E,E[k]-J[j]),E[k]-J[j]) for j in range(min(3,len(J))) for k in range(len(E))]
    cands.sort(key=lambda x:-x[0][0]); print(f,len(J),len(E),[(round(o,3),round(a,2)) for (a,m),o in cands[:3]])
