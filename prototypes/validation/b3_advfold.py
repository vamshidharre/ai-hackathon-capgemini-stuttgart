import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score
from common import *
tr,te,feats=load(); y=tr.contact.values
p=pd.Series(y).value_counts(normalize=True); print('H(y) nats',float(-(p*np.log(p)).sum()))
# row order leak
idx=np.arange(len(tr)); b=(idx//(len(tr)//50)).astype(str)
tri,vai=next(StratifiedKFold(5,shuffle=True,random_state=1).split(tr,y))
tab=pd.DataFrame({'b':b[tri],'y':y[tri]}).groupby('b')['y'].agg(lambda v:v.value_counts().idxmax())
print('row-order lookup macroF1',f1_score(y[vai],pd.Series(b[vai]).map(tab).values,average='macro'))
al=pd.concat([tr[feats],te[feats]],ignore_index=True)
X,_=prep(tr,feats)
fullk=key(al,feats)[:len(tr)]
gk=key(al,['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no'])[:len(tr)]
for name,grp in [('A_random',None),('B_full',fullk),('C_sig',gk)]:
    sp=StratifiedKFold(5,shuffle=True,random_state=42).split(X,y) if grp is None else StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,grp)
    tri,vai=next(sp)
    # sub-sample train fold to the size of the val fold -> mimic 80/20 balance is not needed for AUC
    z=np.zeros(len(tr)); z[vai]=1
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=31,num_threads=1,verbose=-1)
    pp=cross_val_predict(m,X,z,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
    print(name,'adversarial AUC trainfold-vs-valfold',round(roc_auc_score(z,pp),4))
