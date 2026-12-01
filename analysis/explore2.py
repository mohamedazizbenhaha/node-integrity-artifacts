import sys,os; sys.path.append(os.path.join(os.environ['APPDATA'],'Python','Python312','site-packages'))
import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',110)
R='data/raw/ncl_mfc_recalibration_11674137/'
for f in sorted(os.listdir(R)):
    if f.endswith('.csv'):
        d=pd.read_csv(R+f)
        dt=pd.to_datetime(d['DateTime']) if 'DateTime' in d else None
        t=d['Time.d']
        print(f, len(d), 't:',round(t.min(),3),round(t.max(),3), (dt.min(),dt.max()) if dt is not None else '')
        if 'Stage' in d: print(' stages',d['Stage'].unique())
        print(' step median min', (t.diff().median()*1440).round(2), 'max gap d', t.diff().max().round(3), 'n gaps>20min',(t.diff()*1440>20).sum())
b=pd.read_excel(R+'_Batch_Events_data.xlsx',sheet_name=None)
for s,d in b.items():
    print(s); print(d[d['Comments'].notna()][['Batch.Days','Comments']].head(60).to_string())
