import sys; sys.path.insert(0,'.')
import time, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score, mutual_info_score
from common import *
tr,te,feats=load()
al=pd.concat([tr[feats],te[feats]],ignore_index=True)
Xa,_=prep(al,feats); z=np.r_[np.zeros(len(tr)),np.ones(len(te))]
RUNADV=False
t=time.time()
if RUNADV:
 m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=31,num_threads=1,verbose=-1)
 p=cross_val_predict(m,Xa,z,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
 print('adversarial AUC train-vs-test',round(roc_auc_score(z,p),4),'secs',round(time.time()-t,1))
 m.fit(Xa,z); imp=sorted(zip(m.booster_.feature_importance('gain'),feats),reverse=True)[:5]; print('adv top',[(f,round(g)) for g,f in imp])
# single-feature lookup models
X,cats=prep(tr,feats); y=tr.contact.values
tri,vai=next(StratifiedKFold(5,shuffle=True,random_state=1).split(X,y))
out=[]
for c in feats:
    s=X[c]
    if s.dtype.kind=='f' and s.nunique()>50: b=pd.qcut(s.rank(method='first'),50,labels=False).astype(str).where(s.notna(),'NA')
    else: b=s.astype(str)
    b=pd.Series(b).astype(object).fillna('NA').astype(str).values
    tab=pd.DataFrame({'b':b[tri],'y':y[tri]}).groupby('b')['y'].agg(lambda v:v.value_counts().idxmax())
    pred=pd.Series(b[vai]).map(tab).fillna(pd.Series(y[tri]).mode()[0]).values
    mi=mutual_info_score(b,y)
    out.append((f1_score(y[vai],pred,average='macro'),mi,c))
out.sort(reverse=True)
print('single-feature lookup macroF1 / MI(nats):')
for f,mi,c in out: print(f'  {f:.3f}  {mi:.3f}  {c}')
json.dump([dict(f1=f,mi=mi,col=c) for f,mi,c in out],open('single_feature.json','w'),indent=1)
