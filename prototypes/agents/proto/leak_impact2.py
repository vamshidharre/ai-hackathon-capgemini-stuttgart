import pandas as pd, numpy as np, lightgbm as lgb, time, hashlib
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
rng=np.random.default_rng(1)
df=pd.read_csv('/tmp/claude-0/s/740109407822/scratchpad/data/data/train.csv')
y=df.pop('contact'); df=df.drop(columns=['row_id'])
leak=y.map(lambda c:'RC-'+hashlib.md5(c.encode()).hexdigest()[:6]).to_numpy(object)
leak[rng.random(len(df))<0.40]=None            # only filled once routing happened (60% of rows)
df['final_routing_code']=leak
for c in df.columns:
    if df[c].dtype==object or str(df[c].dtype).startswith('str'):
        if df[c].astype(str).str.match(r'^\d{4}-\d{2}-\d{2}$').mean()>0.5:
            df[c]=(pd.to_datetime(df[c],errors='coerce')-pd.Timestamp('2000-01-01')).dt.days
        else: df[c]=df[c].astype('category')
s=df.sample(20000,random_state=0); X=s['final_routing_code'].cat.codes.to_numpy().reshape(-1,1)
pred=cross_val_predict(DecisionTreeClassifier(max_depth=3,class_weight='balanced'),X,y.loc[s.index],cv=StratifiedKFold(3,shuffle=True,random_state=0))
print('single_feature_macro_f1 (profiler stat) = %.3f'%f1_score(y.loc[s.index],pred,average='macro'))
Xtr,Xte,ytr,yte=train_test_split(df,y,test_size=0.2,stratify=y,random_state=0)
m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=63,class_weight='balanced',num_threads=2,verbose=-1).fit(Xtr,ytr)
print('with leak, validation macroF1=%.4f'%f1_score(yte,m.predict(Xte),average='macro'))
Xp=Xte.copy(); Xp['final_routing_code']=pd.Series(pd.NA,index=Xp.index,dtype=Xp['final_routing_code'].dtype)
print('with leak, production (code not yet known) macroF1=%.4f'%f1_score(yte,m.predict(Xp),average='macro'))
