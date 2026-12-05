import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
D='/tmp/claude-0/s/740109407822/scratchpad/data/data/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test_features.csv')
feats=[c for c in tr.columns if c not in ('row_id','contact')]
def h(df,cols): return pd.util.hash_pandas_object(df[cols].astype(str),index=False).values
keys={'full':feats,'dist+wave':['distributor_id','assortment_wave_id'],
 'dist+wave+skuact':['distributor_id','assortment_wave_id','sku_activation_date'],
 'dist+wave+qty':['distributor_id','assortment_wave_id','wave_order_qty'],
 'dist+skuact':['distributor_id','sku_activation_date']}
# actual
for k,c in keys.items():
    a=h(tr,c); b=h(te,c); print('ACTUAL',k, round(np.isin(b,a).mean(),3))
y=tr.contact.values
for name,grp in [('random',None),('group_full',h(tr,feats)),('group_dist+wave',h(tr,keys['dist+wave'])),('group_dist+wave+skuact',h(tr,keys['dist+wave+skuact']))]:
    if grp is None: sp=StratifiedKFold(5,shuffle=True,random_state=0).split(tr,y)
    else: sp=StratifiedGroupKFold(5,shuffle=True,random_state=0).split(tr,y,grp)
    tri,vai=next(sp)
    out=[]
    for k,c in keys.items():
        a=h(tr.iloc[tri],c); b=h(tr.iloc[vai],c); out.append(f"{k}={np.isin(b,a).mean():.3f}")
    print('SIM',name,' '.join(out))
# test-vs-test dup: test rows duplicated within test, train rows dup within train fraction
print('frac train rows in a dup group', pd.Series(h(tr,feats)).duplicated(keep=False).mean(), 'test', pd.Series(h(te,feats)).duplicated(keep=False).mean())
