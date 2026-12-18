"""Replay stratified reading samples and descriptive discovery-term counts."""
import hashlib
import pandas as pd
from expanded_retail import ROOT, OUT, TOPICS, read_source, window
from journey_scan import ADDITIONS

DISCOVERY = {
    '搜索':TOPICS['搜索'],
    '筛选排序':r'\b(?:filters?|filtering|sort by|sorting)\b',
    '浏览导航':r'\b(?:brows(?:e|ing)|navigat(?:e|ion)|categories|category)\b',
    '推荐展示':r'\b(?:recommended items|recommendations|suggested (?:items|products)|sponsored (?:items|products|results)|recommendation feed)\b',
    '找商品':r'\bfind(?:ing)? (?:what|products?|items?|things)\b',
}


# Conservative seed phrases from the qualitative pass; these flags route cases
# for review. They do not establish failure or issue incidence.
ROUTING = {
    '人工服务与升级':r'\b(?:live agents?|live chat|real (?:person|agent)|human (?:agent|support)|call ?backs?|help ?desk)\b',
    '营销触达':r'\b(?:notifications?|pop[ -]?ups?|push ads?|spam (?:emails?|messages?))\b',
    '商家信任':r'\b(?:scam(?:mer|mers|med)?|fraud(?:ulent)?|fake sellers?)\b',
    '积分活动':r'\b(?:reward points?|loyalty points?|earn(?:ed|ing)? (?:points|coins)|redeem (?:points|coins))\b',
    '取消订单':r'\b(?:order.{0,18}cancel(?:l?ed|lation)?|cancel(?:l?ed|ling)? (?:my |the |an )?order)\b',
    '门店协同':r'\b(?:curbside|in[ -]store|store pick[ -]?up|pick[ -]?up (?:time|location)|aisle number)\b',
    '换货':r'\b(?:exchange|exchanging|replacement)\b',
}


def run():
    source,_=read_source('shopping-app-kaggle.zip',True)
    frame=window(source,'2023-08-01','2024-08-01')
    text=frame.content.str.normalize('NFKC').str.casefold().str.split().str.join(' ')
    existing=pd.DataFrame({k:text.str.contains(v) for k,v in (TOPICS|ADDITIONS).items()})
    discovery=pd.DataFrame({k:text.str.contains(v) for k,v in DISCOVERY.items()})
    discovery['任一']=discovery.any(axis=1)
    groups={'遗漏':frame[~existing.any(axis=1) & frame.score.le(2)],
            '售前低星候选':frame[discovery['任一'] & frame.score.le(2)],
            '售前高星候选':frame[discovery['任一'] & frame.score.ge(4)]}
    samples=[]
    for label,g in groups.items():
        take=6 if label=='遗漏' else 3
        for app,part in g.groupby('app'):
            seed=int(hashlib.sha256((label+app+'20261218').encode()).hexdigest()[:8],16)
            chosen=part.sort_values('reviewId').sample(min(len(part),take),random_state=seed)
            samples.append(chosen.assign(stratum=label,population=len(part)))
    sample=pd.concat(samples,ignore_index=True)
    sample['sample_id']=range(1,len(sample)+1)
    sample['fingerprint']=sample.reviewId.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
    sample[['sample_id','stratum','app','population','fingerprint','content']].to_csv(OUT/'journey_reading_sample.csv',index=False)
    codes=pd.read_csv(ROOT/'audit/journey_ai_codes.csv',keep_default_na=False)
    joined=sample.merge(codes,on=['sample_id','fingerprint','stratum','app'],validate='one_to_one')
    assert len(joined)==len(sample)==len(codes)
    joined.groupby(['stratum','stance']).size().rename('n').to_csv(OUT/'reading_stance.csv')
    joined.assign(code=joined.codes.str.split('|',regex=False)).explode('code').groupby(['stratum','code']).size().rename('n').to_csv(OUT/'reading_codes.csv')
    missed=groups['遗漏']
    routing=pd.DataFrame({k:text.loc[missed.index].str.contains(v) for k,v in ROUTING.items()})
    routing['发现入口补充']=discovery.loc[missed.index,'任一']
    routing['任一新线索']=routing.any(axis=1)
    routing.sum().rename('previously_unmatched_low_reviews').to_csv(OUT/'routing_additions.csv')
    # Verify candidate relevance on examples outside the code-development samples.
    fresh=missed[routing['任一新线索'] & ~missed.reviewId.isin(sample.reviewId)]
    check=fresh.sort_values(['app','reviewId']).sample(24,random_state=488)
    verify=check[['app','reviewId','content']].copy()
    verify['matched']=routing.loc[check.index].drop(columns='任一新线索').apply(lambda row:'|'.join(row.index[row]),axis=1)
    verify.to_csv(OUT/'routing_check.csv',index=False)
    results=[]
    for band,mask in [('低星',frame.score.le(2)),('三星',frame.score.eq(3)),('高星',frame.score.ge(4))]:
        for app,g in frame[mask].groupby('app'):
            results.append(dict(band=band,app=app,n=len(g),**discovery.loc[g.index].sum().astype(int).to_dict()))
    pd.DataFrame(results).to_csv(OUT/'discovery_mentions.csv',index=False)
    print({k:len(v) for k,v in groups.items()})
    print(sample.groupby('stratum').size().to_dict())


if __name__=='__main__':run()
