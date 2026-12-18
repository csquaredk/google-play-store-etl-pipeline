"""Replay the expanded retail report from the two local, pinned CSV archives."""
import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/expanded-retail'
FILES = {
    'shopping-app-kaggle.zip': 'ca8920279022a4dd276ce5b7c763f88bba96669aef704a08a833efc6207f1b52',
    'amazon-shopping-daily.zip': '78b684ece5bd9316d83011d76641fcf1004389a6467da3a94d488878cf5bc5e2',
}
TOPICS = {
    '配送': r'\b(?:deliver(?:y|ies|ed|ing)?|shipment[s]?|shipping|shipped|courier[s]?|parcel[s]?)\b',
    '退货退款': r'\b(?:refund(?:s|ed|ing)?|returns?|returned|returning)\b',
    '客服': r'\b(?:customer (?:care|support|service)|support (?:team|agent)|customer representative)\b',
    '支付结账': r'\b(?:payments?|checkout|check out|credit card|debit card|upi)\b',
    '搜索': r'\bsearch(?:es|ed|ing)?\b',
    'AI/Alexa': r'\b(?:ai|alexa)\b',
}


def read_source(name, epoch):
    path = ROOT / 'data' / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f'Source version changed: {name}')
    parts = []
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith('.csv'):
                continue
            with archive.open(member) as stream:
                part = pd.read_csv(stream, usecols=['reviewId','content','score','at'])
            part['app'] = Path(member).stem if epoch else 'Amazon shopping'
            parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    frame['date'] = pd.to_datetime(frame['at'], unit='ms' if epoch else None, errors='coerce')
    valid = (frame.reviewId.notna() & frame.score.isin(range(1,6)) & frame.date.notna()
             & frame.content.fillna('').str.strip().ne(''))
    result = frame[valid].sort_values('date',kind='stable').drop_duplicates(['app','reviewId'], keep='last')
    audit = dict(input_rows=len(frame),invalid=int((~valid).sum()),duplicate_id_rows=int(valid.sum()-len(result)),
                 valid_rows=len(result),start=str(result.date.min()),end=str(result.date.max()))
    return result, audit


def window(frame, start, end):
    return frame[(frame.date>=start) & (frame.date<end)].copy()


def analyze(frame, name):
    frame['month'] = frame.date.dt.to_period('M').astype(str)
    frame['low'] = frame.score.le(2)
    frame['text_key'] = frame.content.str.normalize('NFKC').str.casefold().str.split().str.join(' ')
    frame['detailed'] = (frame.text_key.str.split().str.len().ge(3)
                         & ~frame.duplicated(['app','text_key'],keep=False))
    hits = pd.DataFrame({k:frame.text_key.str.contains(rule) for k,rule in TOPICS.items()})
    hits['AI与搜索'] = hits['搜索'] & hits['AI/Alexa']
    hits['任一主题'] = hits[list(TOPICS)].any(axis=1)
    tables = []
    for view,subset in [('全部',frame),('长且无重复文本',frame[frame.detailed])]:
        for (app,month),g in subset.groupby(['app','month']):
            for band,part in [('低星',g[g.low]),('三星',g[g.score.eq(3)]),('高星',g[g.score.ge(4)])]:
                tables.append(dict(view=view,app=app,month=month,band=band,n=len(part),
                    **{k:int(v) for k,v in hits.loc[part.index].sum().items()}))
    counts = pd.DataFrame(tables)
    counts.to_csv(OUT/f'{name}_mentions.csv', index=False)
    profile=frame.groupby('app').agg(n=('score','size'),avg=('score','mean'),
        low=('low','sum'),detailed=('detailed','sum'),months=('month','nunique'),
        start=('date','min'),end=('date','max'))
    profile.to_csv(OUT/f'{name}_coverage.csv')
    for view in counts.view.unique():
        sums=counts[(counts.view==view)&(counts.band=='低星')].groupby('app')[['n',*hits.columns]].sum()
        print(name,view,'totals',sums.sum().to_dict())
        print('app equal percentages',(100*sums.div(sums.n,axis=0)).mean().round(2).to_dict())
        if view=='全部': print(sums.to_string())
    print(profile.to_string())


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    old,old_audit=read_source('shopping-app-kaggle.zip',True)
    current,current_audit=read_source('amazon-shopping-daily.zip',False)
    recent=window(current,'2026-09-01','2026-12-01')
    with sqlite3.connect((ROOT/'data/aug05-baseline.db').as_uri()+'?mode=ro',uri=True) as db:
        pilot_ids={r[0] for r in db.execute("SELECT store_review_id FROM reviews JOIN apps USING(app_id) WHERE app_name='Amazon'")}
    overlapping=recent.reviewId.isin(pilot_ids)
    analyze(window(old,'2023-08-01','2024-08-01'),'historical')
    analyze(recent[~overlapping].copy(),'recent')
    manifest=dict(source_hashes=FILES,historical=old_audit,daily=current_audit,
        recent_pilot_id_exclusions=int(overlapping.sum()),rules=TOPICS)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(manifest)
