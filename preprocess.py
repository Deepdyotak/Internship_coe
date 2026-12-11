from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dataset'/'cleaned_dataset'
OUT=ROOT/'results'
NOMINAL=2.0
SIGNALS=['Voltage_measured','Current_measured','Temperature_measured']
def main():
    OUT.mkdir(exist_ok=True)
    meta=pd.read_csv(DATA/'metadata.csv')
    meta['Capacity']=pd.to_numeric(meta.Capacity,errors='coerce')
    meta=meta.sort_values(['battery_id','test_id'])
    health=[]; charge=[]; skipped=0
    for bid,g in meta.groupby('battery_id'):
        cycle=0
        for r in g.itertuples():
            if r.type!='discharge': continue
            cycle+=1
            if not np.isfinite(r.Capacity) or r.Capacity<=0: continue
            try:
                d=pd.read_csv(DATA/'data'/str(r.filename))[['Time']+SIGNALS].apply(pd.to_numeric,errors='coerce').dropna().sort_values('Time').drop_duplicates('Time')
                if len(d)<10: raise ValueError('short record')
                t=d.Time.to_numpy(); t=t-t[0]; i=np.maximum(-d.Current_measured.to_numpy(),0)
                ah=np.r_[0,np.cumsum((i[1:]+i[:-1])/2*np.diff(t)/3600)]
                if ah[-1]<=0 or t[-1]<60: raise ValueError('invalid discharge')
                # Fixed first minute: no full-discharge duration or capacity in features.
                w=d.loc[t<=60,SIGNALS]
                if len(w)<3: raise ValueError('insufficient early samples')
                row={'battery_id':bid,'cycle':cycle,'soh':100*r.Capacity/NOMINAL}
                for c in SIGNALS:
                    for stat in ['mean','std','min','max']: row[c+'_'+stat]=getattr(w[c],stat)()
                health.append(row)
                for j in np.unique(np.linspace(0,len(d)-1,40).astype(int)):
                    charge.append({'battery_id':bid,'cycle':cycle,'soh':row['soh'],'voltage':d.Voltage_measured.iloc[j],'current':d.Current_measured.iloc[j],'temperature':d.Temperature_measured.iloc[j],'elapsed_s':t[j],'soc':100*(1-ah[j]/ah[-1])})
            except (OSError,ValueError,KeyError) as e:
                skipped+=1
    for name,rows in [('soh',health),('soc',charge)]:
        if not rows: raise RuntimeError('No usable '+name+' records')
        pd.DataFrame(rows).to_csv(OUT/(name+'_features.csv'),index=False)
    print(f'Health cycles: {len(health)} | SoC samples: {len(charge)} | Skipped: {skipped}')
if __name__=='__main__': main()
