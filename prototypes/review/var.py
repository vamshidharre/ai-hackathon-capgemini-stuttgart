import sys,time,numpy as np,pandas as pd,lightgbm as lgb
sys.path.insert(0,'/tmp/claude-0/s/740109407822/scratchpad/work/validation')
from common import *
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
tr,te,feats=load(); al=pd.concat([tr[feats],te[feats]],ignore_index=True)
X,cats=prep(tr,feats); yl=tr.contact.values; cl=np.unique(yl); y=np.searchsorted(cl,yl)
G=['assortment_wave_id','sku_activation_date','wave_order_qty','packaging_revision_no']
gk=key(al,G)[:len(tr)]; fullk=key(al,feats)[:len(tr)]
Xo=X.copy()
for c in cats: Xo[c]=X[c].cat.codes.replace(-1,np.nan).astype(float)
def run(name,XX,grp,**kw):
    sp=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(XX,y,grp)); pred=np.zeros(len(y),int); t=time.time(); fs=[]
    for a,b in sp:
        p=dict(n_estimators=200,learning_rate=0.1,num_leaves=31,class_weight='balanced',num_threads=2,verbose=-1,random_state=0); p.update(kw)
        m=lgb.LGBMClassifier(**p); m.fit(XX.iloc[a],y[a]); pred[b]=m.predict(XX.iloc[b]); fs.append(f1_score(y[b],pred[b],average='macro'))
    print(name,'macroF1',round(f1_score(y,pred,average='macro'),4),'balacc',round(balanced_accuracy_score(y,pred),4),'fold',np.round(fs,3),round(time.time()-t),'s',flush=True)
which=sys.argv[1]
if which=='sig':
    run('sig ordinal-codes',Xo,gk)
    run('sig native cat, min_data_per_group=50 cat_smooth=50',X,gk,min_data_per_group=50,cat_smooth=50)
else:
    run('dup native',X,fullk); run('dup ordinal-codes',Xo,fullk)
