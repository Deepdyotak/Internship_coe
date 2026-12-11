from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from xgboost import XGBRegressor
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
def main():
    scores=[]
    for target in ['soh','soc']:
        d=pd.read_csv(OUT/(target+'_features.csv')).dropna()
        cols=[c for c in d if c not in ['battery_id','soh','soc']]
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(d,groups=d.battery_id))
        tr,te=d.iloc[a],d.iloc[b]; X=tr[cols]; y=tr[target]
        cv=GroupKFold(n_splits=min(3,tr.battery_id.nunique()))
        specs={'Linear Regression':(make_pipeline(StandardScaler(),LinearRegression()),{}),'Random Forest':(RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=2),{'max_depth':[8,None]}),'XGBoost':(XGBRegressor(n_estimators=100,n_jobs=2,random_state=42),{'max_depth':[3,6]}),'SVR':(make_pipeline(StandardScaler(),SVR(cache_size=200)),{'svr__C':[10,50]})}
        pred=te[['battery_id','cycle',target]].copy(); bundle={'features':cols,'models':{},'test_batteries':sorted(te.battery_id.unique())}; best=float('inf')
        for name,(model,grid) in specs.items():
            # Bound expensive kernel training while retaining battery groups.
            fit=tr.sample(min(len(tr),6000),random_state=42) if name=='SVR' else tr
            search=GridSearchCV(model,grid,cv=cv,scoring='neg_mean_absolute_error',n_jobs=1)
            search.fit(fit[cols],fit[target],groups=fit.battery_id)
            p=search.predict(te[cols]); pred[name]=p
            mse=mean_squared_error(te[target],p); val=-search.best_score_
            scores.append(dict(target=target,model=name,cv_mae=val,MAE=mean_absolute_error(te[target],p),MSE=mse,RMSE=np.sqrt(mse),R2=r2_score(te[target],p)))
            bundle['models'][name]=search.best_estimator_
            if val<best: best=val; bundle['best']=name
            print(target,name,scores[-1],flush=True)
        joblib.dump(bundle,OUT/(target+'_models.joblib')); pred.to_csv(OUT/(target+'_predictions.csv'),index=False)
    pd.DataFrame(scores).to_csv(OUT/'metrics.csv',index=False)
if __name__=='__main__': main()
