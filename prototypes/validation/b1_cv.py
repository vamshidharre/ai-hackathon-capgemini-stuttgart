import sys, time, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
from common import *
tr,te,feats=load()
al=pd.concat([tr[feats],te[feats]],ignore_index=True)
X,cats=prep(tr,feats); y=tr.contact.values
fullk=key(al,feats)[:len(tr)]
G=['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no']
gk=key(al,G)[:len(tr)]
schemes={'A_random':None,'B_group_fullrow':fullk,'C_group_splitsig':gk}
res={}
for name,grp in schemes.items():
    if grp is None: sp=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
    else: sp=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,grp))
    oof=np.empty(len(y),dtype=object); seen=np.zeros(len(y),bool); seenG=np.zeros(len(y),bool)
    t=time.time(); fold=[]
    for tri,vai in sp:
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=63,class_weight='balanced',num_threads=2,verbose=-1,random_state=0)
        m.fit(X.iloc[tri],y[tri]); p=m.predict(X.iloc[vai]); oof[vai]=p
        seen[vai]=np.isin(fullk[vai],fullk[tri]); seenG[vai]=np.isin(gk[vai],gk[tri])
        fold.append(f1_score(y[vai],p,average='macro'))
    r=dict(macro_f1=f1_score(y,oof,average='macro'),bal_acc=balanced_accuracy_score(y,oof),fold_f1=fold,fold_std=float(np.std(fold)),
      val_exact_seen=float(seen.mean()),val_G_seen=float(seenG.mean()),
      f1_seen_rows=f1_score(y[seen],oof[seen],average='macro') if seen.sum() else None,
      acc_seen=float((y[seen]==oof[seen]).mean()) if seen.sum() else None,
      f1_unseen_rows=f1_score(y[~seen],oof[~seen],average='macro'), acc_unseen=float((y[~seen]==oof[~seen]).mean()),
      min_class_per_fold=int(min(pd.Series(y[v]).value_counts().min() for _,v in sp)), n_classes_min_fold=int(min(pd.Series(y[v]).nunique() for _,v in sp)),
      secs=time.time()-t)
    np.save(f'oof_{name}.npy',oof)
    res[name]=r; print(name,json.dumps(r),flush=True)
json.dump(res,open('cv_results.json','w'),indent=1)
