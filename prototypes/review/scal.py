import sys,time,numpy as np,pandas as pd,lightgbm as lgb
sys.path.insert(0,'/tmp/claude-0/s/740109407822/scratchpad/work/validation')
from common import *
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
tr,te,feats=load(); al=pd.concat([tr[feats],te[feats]],ignore_index=True)
X,cats=prep(tr,feats); yl=tr.contact.values; cl=np.unique(yl); y=np.searchsorted(cl,yl); K=len(cl)
G=['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no']
gk=key(al,G)[:len(tr)]
sp=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,gk))
P=np.zeros((len(y),K)); fid=np.zeros(len(y),int); t=time.time()
for i,(a,b) in enumerate(sp):
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.1,num_leaves=31,class_weight='balanced',num_threads=2,verbose=-1,random_state=0)
    m.fit(X.iloc[a],y[a]); P[b]=m.predict_proba(X.iloc[b]); fid[b]=i
print('cv secs',round(time.time()-t,1))
np.save('P_sig.npy',P); np.save('fid_sig.npy',fid)
f=lambda yt,pp: f1_score(yt,pp,average='macro')
def fit_scale(P,y,grid,passes=3):
    w=np.ones(K)
    for _ in range(passes):
        for k in range(K):
            best=(f(y,(P*w).argmax(1)),w[k])
            for g in grid:
                w2=w.copy(); w2[k]=g; s=f(y,(P*w2).argmax(1))
                if s>best[0]+1e-9: best=(s,g)
            w[k]=best[1]
    return w
base=P.argmax(1); print('base macroF1',round(f(y,base),4),'balacc',round(balanced_accuracy_score(y,base),4))
for lo,hi,n in [(0.5,2,11),(0.2,5,21)]:
    grid=np.exp(np.linspace(np.log(lo),np.log(hi),n))
    w=fit_scale(P,y,grid); ins=f(y,(P*w).argmax(1))
    pred=np.empty(len(y),int)
    for i in range(5):
        tr_=fid!=i; wi=fit_scale(P[tr_],y[tr_],grid,passes=2); pred[~tr_]=(P[~tr_]*wi).argmax(1)
    print(f'grid[{lo},{hi}] insample {ins:.4f} nested {f(y,pred):.4f} nested balacc {balanced_accuracy_score(y,pred):.4f}')
