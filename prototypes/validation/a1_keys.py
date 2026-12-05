import pandas as pd, numpy as np, itertools
D='/tmp/claude-0/s/740109407822/scratchpad/data/data/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test_features.csv')
feats=[c for c in tr.columns if c not in ('row_id','contact')]
print(tr.shape, te.shape)
nun={c:tr[c].nunique() for c in feats}
print(sorted(nun.items(), key=lambda x:-x[1]))
def h(df,cols): return pd.util.hash_pandas_object(df[cols].astype(str),index=False)
# full dup
ftr=h(tr,feats); fte=h(te,feats)
print('train dup rows (keep=False):',ftr.duplicated(keep=False).sum(),'unique feature rows',ftr.nunique())
print('test rows in train:',fte.isin(set(ftr)).sum(), 'test dup within test', fte.duplicated(keep=False).sum())
g=tr.groupby(ftr)['contact'].nunique(); print('conflict groups',(g>1).sum(), 'rows in conflict', ftr.isin(g[g>1].index).sum())
gs=ftr.value_counts(); print('dup group size dist', gs.value_counts().sort_index().head(15).to_dict())
# candidate keys overlap
cands=[['distributor_id'],['assortment_wave_id'],['distributor_id','assortment_wave_id'],
 ['distributor_id','assortment_wave_id','product_category_id'],
 ['assortment_wave_id','store_delivery_date'],['distributor_id','sku_activation_date'],
 ['distributor_id','listing_effective_date'],['distributor_id','agreement_start_date','agreement_end_date'],
 ['distributor_id','assortment_wave_id','sku_activation_date'],
 ['distributor_id','assortment_wave_id','listing_effective_date'],
 ['distributor_id','product_category_id','sku_activation_date','listing_effective_date'],
 ['distributor_id','assortment_wave_id','wave_order_qty'],
 ['distributor_id','assortment_wave_id','sku_activation_date','listing_effective_date','units_per_pack'],
 ['store_delivery_date'],['sku_activation_date'],['listing_effective_date'],['agreement_start_date','agreement_end_date'],
 ['distributor_id','sku_activation_date','listing_effective_date','product_category_id','style_variant_type'],
]
for c in cands:
    a=h(tr,c); b=h(te,c)
    sa=set(a); 
    print(f"{'+'.join(c)[:90]:90s} ntr={a.nunique():6d} nte={b.nunique():6d} te_rows_seen={b.isin(sa).mean():.3f} te_keys_seen={pd.Series(b.unique()).isin(sa).mean():.3f} tr_purity={(tr.groupby(a)['contact'].nunique()==1).mean():.3f}")
