import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
from common import *
tr,te,feats=load(); y=tr.contact.values
al=pd.concat([tr[feats],te[feats]],ignore_index=True)
fk=key(al,feats); G=['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no']; gk=key(al,G)
ntr=len(tr)
oof=np.load('oof_A_random.npy',allow_pickle=True)
sp=list(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y))
st=np.zeros(ntr,int)
for tri,vai in sp:
    ex=np.isin(fk[vai],fk[tri]); g=np.isin(gk[vai],gk[tri])
    st[vai]=np.where(ex,0,np.where(g,1,2))
ex_te=np.isin(fk[ntr:],fk[:ntr]); g_te=np.isin(gk[ntr:],gk[:ntr]); st_te=np.where(ex_te,0,np.where(g_te,1,2))
pv=np.bincount(st,minlength=3)/ntr; pt=np.bincount(st_te,minlength=3)/len(st_te)
print('val strata',pv.round(3),'test strata',pt.round(3))
for s in range(3):
    m=st==s; print('stratum',s,'n',m.sum(),'acc',round((oof[m]==y[m]).mean(),4),'macroF1',round(f1_score(y[m],oof[m],average='macro'),4), 'errors',int((oof[m]!=y[m]).sum()))
w=(pt/pv)[st]
print('A unweighted macroF1',round(f1_score(y,oof,average='macro'),4),'balacc',round(balanced_accuracy_score(y,oof),4))
print('A reweighted-to-test macroF1',round(f1_score(y,oof,average='macro',sample_weight=w),4),'balacc',round(balanced_accuracy_score(y,oof,sample_weight=w),4))
# per-class f1 by scheme
res={}
for n in ['A_random','B_group_fullrow','C_group_splitsig']:
    o=np.load(f'oof_{n}.npy',allow_pickle=True); res[n]=f1_score(y,o,average=None,labels=sorted(set(y)))
df=pd.DataFrame(res,index=sorted(set(y))).round(3); df['count']=pd.Series(y).value_counts(); print(df.sort_values('count'))
