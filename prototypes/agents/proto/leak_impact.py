import pandas as pd, numpy as np, lightgbm as lgb, time, sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score
df=pd.read_csv('train_leaky.csv')
y=df.pop('contact'); df=df.drop(columns=['row_id'])
for c in df.columns:
    if df[c].dtype==object or str(df[c].dtype).startswith('str'):
        if df[c].astype(str).str.match(r'^\d{4}-\d{2}-\d{2}$').mean()>0.5:
            df[c]=(pd.to_datetime(df[c],errors='coerce')-pd.Timestamp('2000-01-01')).dt.days
        else: df[c]=df[c].astype('category')
Xtr,Xte,ytr,yte=train_test_split(df,y,test_size=0.2,stratify=y,random_state=0)
def run(cols,label):
    t=time.time(); m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=63,class_weight='balanced',num_threads=2,verbose=-1)
    m.fit(Xtr[cols],ytr); p=m.predict(Xte[cols])
    print(label, 'macroF1=%.4f balacc=%.4f'%(f1_score(yte,p,average='macro'),balanced_accuracy_score(yte,p)), '%.0fs'%(time.time()-t), flush=True)
    return m
allc=list(df.columns); clean=[c for c in allc if c not in ('routing_confirmed_by_team','ticket_no')]
run(clean,'clean (leak cols dropped)')
m=run(allc,'with leak cols         ')
imp=pd.Series(m.booster_.feature_importance('gain'),index=allc).sort_values(ascending=False); print((imp/imp.sum()).head(5).round(3).to_dict())
# production reality: leak column not available at prediction time -> missing
Xp=Xte[allc].copy(); Xp['routing_confirmed_by_team']=pd.Series(pd.NA,index=Xp.index,dtype=Xp['routing_confirmed_by_team'].dtype)
p=m.predict(Xp); print('leaky model, leak col missing at inference: macroF1=%.4f'%f1_score(yte,p,average='macro'))
