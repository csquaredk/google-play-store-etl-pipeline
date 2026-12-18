"""Summarize local source evidence without exporting individual comments."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd


def database_profile(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        batches = pd.read_sql_query("""
            SELECT batch_id, count(*) app_runs, sum(total_scraped) received,
                   sum(rows_inserted) inserted, sum(duplicates_skipped) skipped,
                   round(avg(runtime_seconds), 3) mean_seconds
            FROM ingestion_batches GROUP BY batch_id ORDER BY min(run_id)""", conn)
        counts = conn.execute("""SELECT count(*), count(DISTINCT app_id),
             count(DISTINCT store_review_id), min(review_date), max(review_date),
             sum(CASE WHEN rating IS NULL OR rating NOT BETWEEN 1 AND 5 THEN 1 ELSE 0 END)
             FROM reviews""").fetchone()
        return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    reviews=counts[0], apps=counts[1], unique_ids=counts[2],
                    review_dates=counts[3:5], invalid_ratings=counts[5],
                    integrity=conn.execute('PRAGMA integrity_check').fetchone()[0],
                    fk_violations=len(conn.execute('PRAGMA foreign_key_check').fetchall()),
                    batches=batches.to_dict('records'))


def quality(frame, keep):
    text = frame.review_text.fillna('').str.strip().str.lower()
    short = text.str.split().str.len().lt(3)
    duplicate = text.ne('') & text.duplicated(keep=keep)
    return dict(rows=len(frame), short=int(short.sum()), duplicate=int(duplicate.sum()),
                overlap=int((short & duplicate).sum()), either=int((short | duplicate).sum()),
                all_mean=frame.rating.mean(), retained_mean=frame.rating[~(short | duplicate)].mean())


def retail(db, run):
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        rows = pd.read_sql_query("""SELECT app_name, store_review_id, review_date, rating, raw_text
            FROM reviews JOIN apps USING(app_id) WHERE app_name IN ('Amazon','eBay')""", conn)
    spans = rows.groupby('app_name').review_date.agg(['min','max'])
    comparable = rows[rows.review_date.between(spans['min'].max(), spans['max'].min())]
    reserved = json.loads((run / 'reserved_keys.json').read_text())
    eligible = rows[~(rows.app_name + ':' + rows.store_review_id).isin(reserved) & rows.rating.le(2)]
    rules = {'customer_support':r'\bcustomer (?:service|support)\b',
             'AI_or_Alexa':r'\b(?:ai|alexa)\b',
             'eBay_Live':r'\bebay\s+live\b',
             'search':r'\bsearch(?:ing|es|ed)?\b'}
    findings = []
    for app, group in eligible.groupby('app_name'):
        mentions = {name:int(group.raw_text.str.contains(pattern,case=False,na=False).sum())
                    for name,pattern in rules.items()}
        findings.append(dict(app=app, low_star_nonreserved=len(group), mentions=mentions))
    return dict(common_start=spans['min'].max(),common_end=spans['max'].min(),
                common_window=comparable.groupby('app_name').rating.agg(['size','mean']).to_dict('index'),
                rules=rules,low_star_mentions=findings)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    folder=args.folder
    csv=folder/'master_portfolio_dataset.csv'
    frame=pd.read_csv(csv)
    platform={}
    for name,g in frame.groupby('platform'):
        platform[name]=dict(dates=[g.date.min(),g.date.max()], by_app=g.app_name.value_counts().to_dict(),
                            duplicate_app_id=int(g.duplicated(['app_name','review_id']).sum()),
                            keep_first=quality(g,'first'),mark_all=quality(g,False))
    paired_files={}
    for (app,platform_name),part in frame.groupby(['app_name','platform']):
        path=folder/f'{app}_{platform_name.lower()}_reviews.csv'
        exported=pd.read_csv(path,dtype={'review_id':str})
        paired_files[path.name]=dict(rows=len(exported),unique_ids=exported.review_id.nunique(),
              matching_master_ids=len(set(exported.review_id) & set(part.review_id.astype(str))))
    main_db=folder/'android-store-etl-pipeline/play_store.db'
    print(json.dumps(dict(master_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
        platform=platform,paired_files=paired_files,databases={str(p.relative_to(folder)):database_profile(p) for p in sorted(folder.rglob('*.db'))},
        retail=retail(main_db,args.run)),ensure_ascii=False,indent=2))
