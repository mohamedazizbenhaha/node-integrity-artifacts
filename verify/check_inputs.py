"""Independent check 1: processed 10-min voltages vs raw exports (own binning, no repo code)."""
import numpy as np, pandas as pd, sys
RAW='data/raw/ncl_mfc_recalibration_11674137/'; PROC='data/processed/'
files={'AB219':'Batch_AB_219d_GGA_data_export.csv','AB328':'Batch_AB_328d_GGA_data_export.csv','AB730':'Batch_AB_730d_GGA_data_export.csv',
 'ABRext':'Rext_data_export.csv','CD':'Batch_CD_56d_G+GA+GGA_data_export.csv','FlowABC':'Flow_ABC_728d_GGA_data_export.csv','FlowDEF':'Flow_DEF_67d_GGA_data_export.csv'}
def binmean(t,x):
    bi=np.floor((t-t[0])/(10/1440)).astype(int)
    return pd.Series(x).groupby(bi).mean().values
for seg,f in files.items():
    d=pd.read_csv(RAW+f); d['Stage']=d['Stage'].astype(str) if 'Stage' in d else None; p=pd.read_csv(PROC+f'series_{seg}_10min.csv')
    if seg.startswith('Flow'):
        for st in (1,2,3):
            ds=d[d.Stage==str(st)].reset_index(drop=True); t=ds['Time.d'].to_numpy(float)
            # base clock = first stage (as in repo)
            tb=d[d.Stage=='1']['Time.d'].to_numpy(float)
            for u in ('ABC' if seg=='FlowABC' else 'DEF'):
                v=binmean(tb,ds[u+'.mV'].to_numpy(float)); pv=p[f'V_{u}{st}'].to_numpy(float)
                n=min(len(v),len(pv)); err=np.nanmax(np.abs(v[:n]-pv[:n]))
                print(seg,st,u,'blocks raw',len(v),'proc',len(pv),'max abs diff mV',round(err,5))
    else:
        t=d['Time.d'].to_numpy(float)
        for u in (['BC','BD'] if seg=='CD' else ['BA','BB']):
            v=binmean(t,d[u+'.mV'].to_numpy(float)); pv=p['V_'+u].to_numpy(float)
            n=min(len(v),len(pv)); err=np.nanmax(np.abs(v[:n]-pv[:n]))
            print(seg,u,'blocks raw',len(v),'proc',len(pv),'max abs diff mV',round(err,5), '(float_format %.5g => rel 1e-5)')
