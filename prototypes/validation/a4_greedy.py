import pandas as pd, numpy as np
exec(open('a3_search.py').read().split("cols=[c for c")[0])
print('qty cols identical?', (tr.wave_order_qty==tr.units_per_pack).mean(), (tr.wave_order_qty==tr.total_replenishment_qty).mean(), (tr.sku_activation_date==tr.listing_effective_date).mean(), (tr.buying_office_id==tr.distribution_center_id).mean())
cur=['assortment_wave_id','sku_activation_date','wave_order_qty']
for step in range(4):
    best=[]
    for c in feats:
        if c in cur: continue
        k=key(cur+[c]); act=ov(k,TR,TE); rnd=ov(k,tri,vai)
        best.append((act/rnd if rnd>0 else 9, act, rnd, c))
    best.sort()
    print(cur); [print(f"  ratio={b[0]:.3f} act={b[1]:.3f} rnd={b[2]:.3f} +{b[3]}") for b in best[:6]]
    cur=cur+[best[0][3]]
# within-group label purity of best key in train
for cols in [['assortment_wave_id','sku_activation_date','wave_order_qty'], cur]:
    k=key(cols)[:ntr]
    g=pd.Series(k); sz=g.map(g.value_counts())
    pur=tr.groupby(k)['contact'].nunique()
    print(cols,'ngroups',g.nunique(),'mean size',sz.mean(),'max',sz.max(),'label-pure groups',(pur==1).mean())
