"""Compare the same apps in the historical master CSV using full shared calendar days."""
from pathlib import Path
import sys
import pandas as pd

root=Path(__file__).resolve().parents[1]
out=root/'outputs/evidence-review'
out.mkdir(exist_ok=True,parents=True)
data=pd.read_csv(Path(sys.argv[1]),dtype={'review_id':'string'})
data['when']=pd.to_datetime(data.date,format='mixed',errors='raise')
data['words']=data.review_text.fillna('').str.split().str.len()
rows=[]
for app,part in data.groupby('app_name'):
    spans=part.groupby('platform').when.agg(['min','max'])
    # Discard boundary days. Historical timestamps have no verified common timezone.
    start=spans['min'].max().normalize()+pd.Timedelta(days=1)
    end=spans['max'].min().normalize()
    for platform,g in part.groupby('platform'):
        for view,p in [('full',g),('shared_full_days',g[g.when.ge(start)&g.when.lt(end)])]:
            rows.append(dict(app=app,platform=platform,view=view,common_days=max(0,(end-start).days),
                             n=len(p),rating=p.rating.mean(),short=p.words.le(2).mean(),words=p.words.median(),
                             missing_id=p.review_id.isna().sum(),dupe_ids=p.review_id.duplicated().sum()))
t=pd.DataFrame(rows);t.to_csv(out/'source_panel.csv',index=False)
for view,g in t.groupby('view'):
    counts=g.pivot(index='app',columns='platform',values='n')
    paired=counts.index[counts.min(axis=1)>=20]
    print(view,'paired apps >=20 records per store',len(paired),'row counts',g.groupby('platform').n.sum().to_dict())
    print(g[g.app.isin(paired)].groupby('platform')[['n','rating','short','words']].mean().round(3))
print('common days',t.common_days.min(),t.common_days.max())
