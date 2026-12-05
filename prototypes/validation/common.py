import pandas as pd, numpy as np, re
D='/tmp/claude-0/s/740109407822/scratchpad/data/data/'
def load():
    tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test_features.csv')
    feats=[c for c in tr.columns if c not in ('row_id','contact')]
    return tr,te,feats
DATE_RE=re.compile(r'^\d{4}-\d{2}-\d{2}$')
def prep(df,feats,cats=None):
    X=pd.DataFrame(index=df.index)
    for c in feats:
        s=df[c]
        if s.dtype.kind in 'OUT' or str(s.dtype) in ('str','string'):
            nn=s.dropna().astype(str)
            if len(nn) and nn.head(200).str.match(DATE_RE).mean()>0.95:
                d=pd.to_datetime(s,errors='coerce')
                X[c]=((d-pd.Timestamp('1970-01-01')).dt.days).astype('float')
            else:
                X[c]=s.astype(str).where(s.notna(),None)
        else: X[c]=s.astype(float)
    if cats is None: cats={c:sorted(X[c].dropna().unique()) for c in X.columns if X[c].dtype==object or str(X[c].dtype) in ('str','string')}
    for c,v in cats.items(): X[c]=pd.Categorical(X[c],categories=v)
    return X,cats
def key(df,cols):
    k=np.zeros(len(df),dtype=np.int64)
    for c in cols:
        f=pd.factorize(df[c].astype(str))[0].astype(np.int64)
        k=pd.factorize(k*(f.max()+2)+f)[0].astype(np.int64)
    return k
