import sys,os; sys.path.append(os.path.join(os.environ['APPDATA'],'Python','Python312','site-packages'))
import pandas as pd
R='data/raw/ncl_mfc_recalibration_11674137/'
for f in ['_Batch_Events_data.xlsx','_Flow_Events_data.xlsx','Rext_CE_RESPTIME.xlsx']:
    x=pd.ExcelFile(R+f)
    for s in x.sheet_names:
        d=x.parse(s)
        print('###',f,s,d.shape); print(list(d.columns)); print(d.head(3).to_string()[:1200])
