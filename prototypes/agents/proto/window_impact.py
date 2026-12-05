import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
df=pd.read_csv('/tmp/claude-0/s/740109407822/scratchpad/data/data/train.csv')
y=df.pop('contact'); df=df.drop(columns=['row_id','onboarding_mode_code','buyer_review_code','catalog_source_channel'])
dates=[c for c in df.columns if df[c].astype(str).str.match(r'^\d{4}-\d{2}-\d{2}$').mean()>0.5]
D={c:pd.to_datetime(df[c],errors='coerce') for c in dates}
base=df.copy()
for c in dates: base[c]=(D[c]-pd.Timestamp('2000-01-01')).dt.days
for c in base.columns:
    if base[c].dtype==object or str(base[c].dtype).startswith('str'): base[c]=base[c].astype('category')
llm=base.copy()
end=D['agreement_end_date'].where(D['agreement_end_date']<pd.Timestamp('2090-01-01'))
llm['delivery_in_agreement']=((D['agreement_start_date']<=D['store_delivery_date'])&(D['store_delivery_date']<=D['agreement_end_date'])).astype(int)
llm['agreement_evergreen']=(D['agreement_end_date']>=pd.Timestamp('2090-01-01')).astype(int)
llm['days_compliance_to_delivery']=(D['store_delivery_date']-D['compliance_check_date']).dt.days
llm['days_agreement_start_to_delivery']=(D['store_delivery_date']-D['agreement_start_date']).dt.days
llm['days_delivery_to_agreement_end']=(end-D['store_delivery_date']).dt.days
skf=StratifiedKFold(3,shuffle=True,random_state=0)
for name,X in [('base (raw date ordinals)',base),('+ LLM-chosen window/delta feats',llm)]:
    sc=[]
    for tr,te in skf.split(X,y):
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=63,class_weight='balanced',num_threads=2,verbose=-1).fit(X.iloc[tr],y.iloc[tr])
        sc.append(f1_score(y.iloc[te],m.predict(X.iloc[te]),average='macro'))
    print(name,'3-fold macroF1 mean=%.4f std=%.4f'%(np.mean(sc),np.std(sc)),[round(s,4) for s in sc],flush=True)
