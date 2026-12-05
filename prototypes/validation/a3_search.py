import pandas as pd, numpy as np, itertools, time
from sklearn.model_selection import StratifiedKFold
D='/tmp/claude-0/s/740109407822/scratchpad/data/data/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test_features.csv')
feats=[c for c in tr.columns if c not in ('row_id','contact')]
al=pd.concat([tr[feats],te[feats]],ignore_index=True)
codes={c:pd.factorize(al[c].astype(str))[0].astype(np.int64) for c in feats}
card={c:codes[c].max()+1 for c in feats}
ntr=len(tr)
tri,vai=next(StratifiedKFold(5,shuffle=True,random_state=0).split(tr,tr.contact))
def key(cols):
    k=np.zeros(len(al),dtype=np.int64)
    for c in cols:
        k=k*card[c]+codes[c]
        k=pd.factorize(k)[0].astype(np.int64)
    return k
def ov(k,a_idx,b_idx): return np.isin(k[b_idx],np.unique(k[a_idx])).mean()
TR=np.arange(ntr); TE=np.arange(ntr,len(al))
cols=[c for c in feats if card[c]>=10]
res=[]
t=time.time()
for r in (1,2,3):
    for cmb in itertools.combinations(cols,r):
        k=key(cmb)
        act=ov(k,TR,TE); rnd=ov(k,tri,vai)
        res.append((rnd-act,act,rnd,'+'.join(cmb)))
print('time',time.time()-t)
res.sort(reverse=True)
for x in res[:25]: print(f"gap={x[0]:.3f} actual={x[1]:.3f} random={x[2]:.3f} {x[3]}")
