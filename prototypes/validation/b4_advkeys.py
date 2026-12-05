import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from common import *
tr,te,feats=load(); y=tr.contact.values
al=pd.concat([tr[feats],te[feats]],ignore_index=True); X,_=prep(tr,feats)
fullk=key(al,feats)
base=['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no']
for name,cols in [('G3',base[:3]),('G5',base+['listing_effective_date']),('G7',base+['listing_effective_date','catalog_approval_date','sku_lifecycle_stage'])]:
    k=key(al,cols); kt=k[:len(tr)]
    tri,vai=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,kt))
    z=np.zeros(len(tr)); z[vai]=1
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=31,num_threads=1,verbose=-1)
    pp=cross_val_predict(m,X,z,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
    print(name,'AUC',round(roc_auc_score(z,pp),4),'test-overlap of key',round(np.isin(k[len(tr):],kt).mean(),3))
