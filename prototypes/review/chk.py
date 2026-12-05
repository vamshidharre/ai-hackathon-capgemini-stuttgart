import pandas as pd, numpy as np, sys
D='/tmp/claude-0/s/740109407822/scratchpad/data/data/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test_features.csv')
y=tr['contact']; vc=y.value_counts()
feats=[c for c in te.columns if c!='row_id']
# 1 signature overlap
from sklearn.model_selection import StratifiedKFold
key=['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no']
def k(df,cols): return pd.util.hash_pandas_object(df[cols].astype(str),index=False).values
ktr,kte=k(tr,key),k(te,key)
print('act key overlap',np.isin(kte,ktr).mean())
tri,vai=next(StratifiedKFold(5,shuffle=True,random_state=0).split(tr,y))
print('rnd key overlap',np.isin(ktr[vai],ktr[tri]).mean())
rtr,rte=k(tr,feats),k(te,feats)
print('exact overlap',np.isin(rte,rtr).mean(), 'rnd',np.isin(rtr[vai],rtr[tri]).mean())
# dup rows count definitions
print('dup rows (duplicated keep=first)',pd.Series(rtr).duplicated().sum(),'rows in dup groups',pd.Series(rtr).duplicated(keep=False).sum())
# 2 near-constant
for c in feats:
    s=tr[c]; top=s.value_counts(dropna=False).iloc[0]; non=len(s)-top
    if non<200: print('nearconst?',c,non, s.isna().mean().round(4))
# 3 expected test counts for rare classes
exp=(vc/len(tr)*len(te)).round(1)
print(exp.tail(8).to_dict())
for p in ['/tmp/claude-0/s/740109407822/scratchpad/work/packaging/out/case/submission.csv']:
    try:
        s=pd.read_csv(p); print(p, s['contact'].value_counts().tail(8).to_dict())
    except Exception as e: print(e)
