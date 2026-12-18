"""Exploratory mention scan on the same frozen 11-app panel used in the report."""
from expanded_retail import OUT, TOPICS, read_source, window
import pandas as pd

ADDITIONS = {
    '价格优惠': r'\b(?:pric(?:e|es|ing)|expensive|overpriced|coupons?|discounts?|promo codes?)\b',
    '购物车': r'\b(?:shopping cart|cart|basket)\b',
    '商品信息与质量': r'\b(?:descriptions?|counterfeit|defective|damaged|product quality|poor quality|wrong (?:item|size|product))\b',
    '账号访问': r'\b(?:log[ -]?in|sign[ -]?in|password|verification code|locked out)\b',
    '技术性能': r'\b(?:crash(?:es|ed|ing)?|freez(?:e|es|ing)|frozen|laggy|keeps? loading)\b',
}
if __name__ == '__main__':
    data,_=read_source('shopping-app-kaggle.zip',True)
    panel=window(data,'2023-08-01','2024-08-01')
    terms=panel.content.str.normalize('NFKC').str.casefold().str.split().str.join(' ')
    hits=pd.DataFrame({k:terms.str.contains(v) for k,v in (TOPICS|ADDITIONS).items()})
    hits['原六组任一']=hits[list(TOPICS)].any(axis=1)
    hits['扩展任一']=hits[list(TOPICS)+list(ADDITIONS)].any(axis=1)
    rows=[]
    for topic,match in hits.items():
        low=match[panel.score.le(2)]; high=match[panel.score.ge(4)]
        rows.append(dict(topic=topic,low_n=len(low),low_hits=low.sum(),low_pct=100*low.mean(),
                         high_n=len(high),high_hits=high.sum(),high_pct=100*high.mean(),
                         gap_pp=100*(low.mean()-high.mean())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'journey_scan.csv',index=False)
    print(table[['topic','low_hits','low_pct','high_pct','gap_pp']].round(1).to_string(index=False))
