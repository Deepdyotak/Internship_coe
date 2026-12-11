import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path
from energy_management import recommend
st.set_page_config(page_title='EV Battery Intelligence',page_icon='🔋',layout='wide')
R=Path(__file__).resolve().parent/'results'
st.title('🔋 EV Battery Intelligence Lab')
st.caption('NASA discharge data | AI estimation and advisory energy management')
if not (R/'metrics.csv').exists():
    st.error('Run preprocess.py and train_models.py first.'); st.stop()
@st.cache_data
def read(name): return pd.read_csv(R/name)
@st.cache_resource
def load(target): return joblib.load(R/(target+'_models.joblib'))
metrics=read('metrics.csv'); h=read('soh_predictions.csv'); s=read('soc_predictions.csv')
bid=st.sidebar.selectbox('Held-out battery',sorted(set(h.battery_id)&set(s.battery_id)))
h=h[h.battery_id==bid].sort_values('cycle'); s=s[s.battery_id==bid]
cycle=st.sidebar.selectbox('Discharge cycle',h.cycle.tolist()); hr=h[h.cycle==cycle].iloc[0]; sr=s[s.cycle==cycle].reset_index(drop=True)
idx=st.sidebar.slider('Discharge sample',0,len(sr)-1,0); sample=sr.iloc[idx]
hm=st.sidebar.selectbox('SoH model',list(load('soh')['models']),index=list(load('soh')['models']).index(load('soh')['best']))
sm=st.sidebar.selectbox('SoC model',list(load('soc')['models']),index=list(load('soc')['models']).index(load('soc')['best']))
soh=float(hr[hm]); soc=float(sample[sm]); raw=read('soc_features.csv'); raw=raw[(raw.battery_id==bid)&(raw.cycle==cycle)].reset_index(drop=True).iloc[idx]
a,b,c,d=st.columns(4); a.metric('Predicted SoC',f'{soc:.1f}%'); b.metric('Predicted SoH',f'{soh:.1f}%'); c.metric('Voltage',f'{raw.voltage:.2f} V'); d.metric('Temperature',f'{raw.temperature:.1f} °C')
tabs=st.tabs(['Battery monitoring','SoC estimation','SoH degradation','Model comparison','Energy management'])
with tabs[0]:
    st.write('Measured current (A)',raw.current); st.write('Reference SoC / SoH',round(sample.soc,2),round(hr.soh,2)); st.progress(float(max(0,min(1,soc/100)))); st.caption('Replay of recorded discharge samples, not live hardware.')
with tabs[1]:
    st.plotly_chart(px.line(sr.reset_index(),x='index',y=['soc',sm],labels={'index':'Discharge sample','value':'SoC (%)'}),use_container_width=True)
with tabs[2]:
    fig=px.line(h,x='cycle',y=['soh',hm],labels={'value':'SoH (%)'}); fig.add_hline(y=80,line_dash='dash'); fig.add_hline(y=90,line_dash='dash'); st.plotly_chart(fig,use_container_width=True)
with tabs[3]:
    st.dataframe(metrics,use_container_width=True); st.plotly_chart(px.bar(metrics,x='model',y='RMSE',color='target',barmode='group'),use_container_width=True); st.download_button('Download metrics',metrics.to_csv(index=False),'metrics.csv')
    target=st.radio('Prediction comparison',['soh','soc'],horizontal=True); p=read(target+'_predictions.csv'); m=hm if target=='soh' else sm; st.plotly_chart(px.scatter(p,x=target,y=m,color='battery_id'),use_container_width=True)
with tabs[4]:
    st.subheader('Operating-condition scenario'); temp=st.slider('Scenario temperature (°C)',-10.,70.,float(max(-10,min(70,raw.temperature))))
    old=h[h.cycle<=cycle-50]; drop=float(old.iloc[-1][hm]-soh) if len(old) else None
    health,mode,alerts=recommend(soc,soh,temp,drop); st.metric('Health classification',health); st.info(mode)
    for alert in alerts: st.warning(alert)
    st.caption('Illustrative advisory thresholds, not validated BMS controls. Temperature scenario changes advice, not recorded model predictions.')
