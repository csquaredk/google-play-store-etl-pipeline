"""Local PoC for an authorized existing SQLite snapshot; no network access.
Ratings are weak labels, never independent sentiment truth.
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from android_pipeline import normalize, transform_data

LABELS=['negative','neutral','positive']


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n')


def read_snapshot(db, apps):
    path=Path(db).resolve(strict=True)
    if not apps:
        raise ValueError('Select at least one app')
    placeholders = ','.join('?' for _ in apps)
    c=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:
        df=pd.read_sql_query(f'''SELECT a.app_name,a.category,r.* FROM reviews r
           JOIN apps a USING(app_id) WHERE a.app_name IN ({placeholders})
           ORDER BY r.internal_id''',c,params=apps)
    finally:
        c.close()
    if not apps or set(apps)-set(df.app_name):
        raise ValueError('Explicit app list must be present in database')
    df=df[df.app_name.isin(apps)].copy()
    if df.empty: raise ValueError('No rows for selected apps')
    # Recompute flags rather than trusting legacy ID-duplicate flags.
    chunks=[]
    for _, part in df.groupby('app_name'):
        chunks.append(transform_data(part))
    df=pd.concat(chunks,ignore_index=True)
    if not df.rating.isin([1,2,3,4,5]).all(): raise ValueError('Invalid rating')
    df['label']=df.rating.map({1:'negative',2:'negative',3:'neutral',4:'positive',5:'positive'})
    df['key']=df.app_name.astype(str)+':'+df.store_review_id.astype(str)
    if df.store_review_id.isna().any() or df.store_review_id.str.strip().eq('').any():
        raise ValueError('Missing source review ID')
    if df.key.duplicated().any(): raise ValueError('Duplicate identity')
    return df


def summarize(df):
    rows=[]
    for app,raw in df.groupby('app_name'):
        for view,part in [('raw',raw),('high_information',raw[raw.is_clean_baseline])]:
            n=len(part)
            rows.append(dict(app=app,view=view,n=n,
                date_min=part.review_date.min() if n else None,
                date_max=part.review_date.max() if n else None,
                mean_rating=float(part.rating.mean()) if n else None,
                rating_counts=part.rating.value_counts().sort_index().to_dict(),
                low_signal_pct=100*part.is_low_signal.mean() if n else None,
                duplicate_text_pct=100*part.is_duplicate.mean() if n else None,
                low_signal_and_duplicate_pct=100*(part.is_low_signal & part.is_duplicate).mean() if n else None,
                excluded_by_any_flag_pct=100*(~part.is_clean_baseline).mean() if n else None,
                english_heuristic_pct=100*part.is_english_flag.mean() if n else None))
    return rows


def prepare(db,apps,out,manual_n=100):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError('Use a new output directory to preserve prior artifacts')
    df=read_snapshot(db,apps)
    # Uniform random sample of raw population, sampled BEFORE any model, no ratings in annotation file.
    sample=df.sample(n=min(manual_n,len(df)),random_state=42)
    out.mkdir(parents=True,exist_ok=True)
    blind=sample[['key','app_name','raw_text']].copy(); blind['label']=''
    blind.to_csv(out/'human_annotation.csv',index=False)
    write_json(out/'reserved_keys.json',sample.key.tolist())
    digest=hashlib.sha256(Path(db).read_bytes()).hexdigest()
    write_json(out/'manifest.json',dict(source_sha256=digest,apps=apps,n=len(df),
        reserved=len(sample),seed=42,views=summarize(df),
        provenance='Local SQLite snapshot identified by source_sha256',
        limitations=['Convenience sample, not representative customers','Requested locale does not verify residence',
        'English and word-count flags are heuristics','Quality filtering changes the population']))
    return df


def split_for_training(df,reserved):
    # Reserve all normalized copies of human-review items, even across apps.
    blocked=set(df.loc[df.key.isin(reserved),'clean_text'])
    pool=df[df.is_clean_baseline & ~df.clean_text.isin(blocked)].copy()
    pool=pool.sort_values(['review_date','key'])
    if len(pool)<2: raise ValueError('Insufficient nonreserved high-information data')
    cutoff=pool.review_date.iloc[int(len(pool)*.8)]
    train=pool[pool.review_date<cutoff].copy(); test=pool[pool.review_date>=cutoff].copy()
    # Purge exact normalized text overlap and duplicate groups within each split.
    train=train[~train.clean_text.isin(set(test.clean_text))].drop_duplicates('clean_text')
    test=test.drop_duplicates('clean_text')
    return train,test


def metrics(y,pred):
    return dict(report=classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0),
                confusion_matrix=confusion_matrix(y,pred,labels=LABELS).tolist(),label_order=LABELS)


def train_model(db,apps,out):
    out=Path(out); manifest=json.loads((out/'manifest.json').read_text())
    if hashlib.sha256(Path(db).read_bytes()).hexdigest()!=manifest['source_sha256'] or apps!=manifest['apps']:
        raise ValueError('Snapshot or app selection changed; prepare a new run')
    if (out/'model.joblib').exists(): raise ValueError('Model already exists; prepare a new run')
    df=read_snapshot(db,apps); reserved=json.loads((out/'reserved_keys.json').read_text())
    train,test=split_for_training(df,reserved)
    for name,part,minimum in [('train',train,20),('test',test,5)]:
        if any((part.label==label).sum()<minimum for label in LABELS):
            raise ValueError(f'{name} requires at least {minimum} independent texts per class; do not fabricate/oversample test data')
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000),
        LogisticRegression(class_weight='balanced',random_state=42,max_iter=1000))
    model.fit(train.clean_text,train.label)
    dummy=DummyClassifier(strategy='most_frequent').fit(train.clean_text,train.label)
    result=dict(target='rating-derived proxy, not independent sentiment',n_train=len(train),n_test=len(test),
        train_dates=[train.review_date.min(),train.review_date.max()],
        test_dates=[test.review_date.min(),test.review_date.max()],
        train_counts=train.label.value_counts().to_dict(),test_counts=test.label.value_counts().to_dict(),
        tfidf_logistic=metrics(test.label,model.predict(test.clean_text)),
        majority=metrics(test.label,dummy.predict(test.clean_text)),seed=42)
    write_json(out/'proxy_evaluation.json',result)
    write_json(out/'split_keys.json',dict(train=train.key.tolist(),test=test.key.tolist()))
    joblib.dump(model,out/'model.joblib')
    print(json.dumps(result,indent=2))


def evaluate_human(out,labels):
    out=Path(out)
    blind=pd.read_csv(out/'human_annotation.csv',keep_default_na=False)
    annotated=pd.read_csv(labels,keep_default_na=False)
    if annotated.key.duplicated().any() or set(annotated.key)!=set(blind.key):
        raise ValueError('Exactly the reserved keys must be labeled once each')
    if not annotated.label.isin(LABELS+['uncertain']).all():
        raise ValueError('Complete all labels: negative / neutral / positive / uncertain')
    # Text comes from the original blinded sample, not potentially edited annotation text.
    joined=blind.drop(columns='label').merge(annotated[['key','label']],on='key',validate='one_to_one')
    valid=joined[joined.label!='uncertain']
    if valid.empty: raise ValueError('No unambiguous human labels')
    # Load only this run's trusted locally created model, never third-party pickle files.
    model=joblib.load(out/'model.joblib')
    result=metrics(valid.label,model.predict(valid.raw_text.map(normalize)))
    result.update(n_reserved=len(joined),n_evaluated=len(valid),n_uncertain=len(joined)-len(valid),
        scope='Independent reserved raw sample; includes low-information and non-English cases',
        annotator_provenance='Record annotator identities, dates, blinding, and adjudication separately')
    write_json(out/'human_evaluation.json',result)
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','train','evaluate'])
    parser.add_argument('--db'); parser.add_argument('--apps',nargs='+')
    parser.add_argument('--out',required=True); parser.add_argument('--labels')
    parser.add_argument('--manual-n',type=int,default=100)
    args=parser.parse_args()
    if args.command=='evaluate':
        if not args.labels: parser.error('--labels required')
        evaluate_human(args.out,args.labels)
    else:
        if not args.db or not args.apps: parser.error('--db and --apps required')
        if args.manual_n<1: parser.error('--manual-n must be positive')
        if args.command=='prepare': prepare(args.db,args.apps,args.out,args.manual_n)
        else: train_model(args.db,args.apps,args.out)


if __name__=='__main__': main()
