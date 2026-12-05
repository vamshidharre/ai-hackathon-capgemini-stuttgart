import sys; sys.path.insert(0,'.')
import time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from common import *
tr,te,feats=load(); y=tr.contact.values
al=pd.concat([tr[feats],te[feats]],ignore_index=True)
X,_=prep(tr,feats)
Xd=X.copy()
for c in Xd.columns:
    if isinstance(Xd[c].dtype,pd.CategoricalDtype): Xd[c]=Xd[c].cat.codes
Xd=Xd.fillna(-999)
fk=key(al,feats)[:len(tr)]; gk=key(al,['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no'])[:len(tr)]
models={'DT_d20':lambda: DecisionTreeClassifier(max_depth=20,class_weight='balanced',random_state=0),
        'LGBM_l15_mcs10':lambda: lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=15,min_child_samples=10,colsample_bytree=0.7,class_weight='balanced',num_threads=2,verbose=-1,random_state=0)}
for sname,g in [('B',fk),('C',gk)]:
    sp=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))
    for mname,mk in models.items():
        t=time.time(); oof=np.empty(len(y),dtype=object)
        for tri,vai in sp:
            XX=Xd if mname.startswith('DT') else X
            m=mk().fit(XX.iloc[tri],y[tri]); oof[vai]=m.predict(XX.iloc[vai])
        print(sname,mname,'macroF1',round(f1_score(y,oof,average='macro'),4),'secs',round(time.time()-t),flush=True)
