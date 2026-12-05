import pandas as pd
D='/tmp/claude-0/s/740109407822/scratchpad/data/data/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test_features.csv')
for c in ['requires_custom_display','is_regulated_goods','catalog_approval_type']:
    dom=tr[c].value_counts(dropna=False).index[0]
    m=tr[c].ne(dom) if pd.notna(dom) else tr[c].notna()
    print(c,'dominant',dom,'minority rows',m.sum(),'test minority',(te[c].ne(dom)).sum())
    print(tr.loc[m,'contact'].value_counts().head(5).to_dict())
    print('class share of minority among class:',(tr.loc[m,'contact'].value_counts()/tr['contact'].value_counts()).dropna().sort_values(ascending=False).head(3).round(3).to_dict())
