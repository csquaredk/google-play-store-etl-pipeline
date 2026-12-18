"""Bounded Google Play ETL. No network activity on import or without --live."""
import argparse
import datetime as dt
import logging
import re
import sqlite3
import time
import unicodedata
import uuid
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from play_source import Sort, reviews
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0
LOG = logging.getLogger(__name__)
RAW_COLUMNS = ['store_review_id', 'rating', 'review_date', 'app_version',
               'language_code', 'raw_text', 'thumbs_up_count']


def normalize(text):
    if text is None or pd.isna(text):
        return ''
    return ' '.join(unicodedata.normalize('NFKC', str(text)).casefold().split())


def is_english(text):
    """Heuristic only; preserve Unicode and retain all raw rows regardless."""
    if len(re.findall(r'[^\W\d_]', str(text))) < 3:
        return False
    try:
        return detect(str(text)) == 'en'
    except LangDetectException:
        return False


@contextmanager
def connect(db_name):
    conn = sqlite3.connect(db_name, timeout=30)
    conn.execute('PRAGMA foreign_keys=ON')
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_name='play_store.db'):
    """Additive initialization; existing reviews are never removed or overwritten."""
    with connect(db_name) as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS apps (
          app_id INTEGER PRIMARY KEY AUTOINCREMENT, app_name TEXT NOT NULL UNIQUE,
          platform TEXT DEFAULT 'Android', category TEXT, store_url TEXT);
        CREATE TABLE IF NOT EXISTS ingestion_batches (
          run_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT,
          run_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP, app_name TEXT,
          total_scraped INTEGER, rows_inserted INTEGER, duplicates_skipped INTEGER,
          runtime_seconds REAL, status TEXT);
        CREATE TABLE IF NOT EXISTS reviews (
          internal_id INTEGER PRIMARY KEY AUTOINCREMENT,
          app_id INTEGER NOT NULL REFERENCES apps(app_id),
          run_id INTEGER NOT NULL REFERENCES ingestion_batches(run_id),
          store_review_id TEXT NOT NULL UNIQUE CHECK(length(trim(store_review_id))>0),
          rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), review_date TEXT,
          app_version TEXT, language_code TEXT, raw_text TEXT, clean_text TEXT,
          word_count INTEGER, thumbs_up_count INTEGER, is_low_signal BOOLEAN,
          is_duplicate BOOLEAN, is_english_flag BOOLEAN, is_clean_baseline BOOLEAN);
        ''')
        extra = {'error_message': 'TEXT', 'requested_count': 'INTEGER',
                 'request_lang': 'TEXT', 'request_country': 'TEXT', 'stop_reason': 'TEXT'}
        columns = {r[1] for r in c.execute('PRAGMA table_info(ingestion_batches)')}
        for name, kind in extra.items():
            if name not in columns:
                c.execute(f'ALTER TABLE ingestion_batches ADD COLUMN {name} {kind}')
        c.executescript('''
        CREATE INDEX IF NOT EXISTS reviews_app_date ON reviews(app_id, review_date);
        CREATE INDEX IF NOT EXISTS reviews_run ON reviews(run_id);
        CREATE INDEX IF NOT EXISTS reviews_text ON reviews(app_id, clean_text);
        CREATE VIEW IF NOT EXISTS raw_reviews AS SELECT * FROM reviews;
        CREATE VIEW IF NOT EXISTS high_information_reviews AS
          SELECT * FROM reviews WHERE is_clean_baseline=1;
        ''')


def extract_android_reviews(app_name, app_id, target_reviews=1000, *,
                            max_pages=10, sleep_seconds=2, lang='en', country='us'):
    if target_reviews < 1 or max_pages < 1 or sleep_seconds < 0:
        raise ValueError('Positive target/max_pages and nonnegative sleep required')
    collected, seen_ids, seen_tokens = [], set(), set()
    token = None
    stop = 'page_limit'
    for page in range(max_pages):
        if page:
            time.sleep(sleep_seconds)
        # Errors propagate: no silently successful partial batch, no bypass/retry on denial.
        result, token = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST,
                                count=min(200, target_reviews-len(collected)),
                                continuation_token=token)
        added = 0
        for row in result:
            rid = row.get('reviewId')
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError('Missing review ID from source')
            if rid not in seen_ids:
                seen_ids.add(rid)
                collected.append(dict(store_review_id=rid, rating=row['score'],
                    review_date=row['at'], app_version=row.get('reviewCreatedVersion'),
                    language_code=lang, raw_text=row.get('content'),
                    thumbs_up_count=row.get('thumbsUpCount', 0)))
                added += 1
            if len(collected) == target_reviews:
                break
        if len(collected) >= target_reviews:
            stop = 'target_reached'; break
        if not result or token is None:
            stop = 'exhausted'; break
        marker = repr(token)
        if not added or marker in seen_tokens:
            stop = 'no_progress'; break
        seen_tokens.add(marker)
    out = pd.DataFrame(collected, columns=RAW_COLUMNS)
    out.attrs['stop_reason'] = stop
    LOG.info('extract app=%s rows=%s stop=%s', app_name, len(out), stop)
    return out


def transform_data(df):
    out = df.copy()
    if out.empty:
        return out
    missing = set(RAW_COLUMNS) - set(out.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    # Legacy scraper timestamps had no timezone. Preserve that uncertainty.
    # New source timestamps carry an offset; normalize only these to UTC.
    def stored_date(value):
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            raise ValueError('Review date is required')
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert('UTC')
        return stamp.isoformat(sep=' ')

    out['review_date'] = out.review_date.map(stored_date)
    out['clean_text'] = out.raw_text.map(normalize)
    out['word_count'] = out.clean_text.str.split().str.len()
    # Text repetition is distinct from store ID idempotency.
    out['is_duplicate'] = out.duplicated('clean_text', keep=False) & out.clean_text.ne('')
    out['is_low_signal'] = out.word_count.lt(3)
    out['is_english_flag'] = out.clean_text.map(is_english)
    out['is_clean_baseline'] = ~(out.is_duplicate | out.is_low_signal | ~out.is_english_flag)
    return out


def load_to_sqlite(df, app_name, category, store_url, runtime_seconds, batch_id,
                   db_name='play_store.db', *, requested_count=None, lang='en', country='us'):
    # Validate whole frame before writing anything, including legacy databases lacking CHECKs.
    if not df.empty:
        if df.store_review_id.isna().any() or not df.store_review_id.map(lambda v: isinstance(v,str) and bool(v.strip())).all():
            raise ValueError('Review IDs must be nonempty strings')
        if not df.rating.isin([1,2,3,4,5]).all():
            raise ValueError('Ratings must be integers 1..5')
        if pd.to_datetime(df.review_date, format='mixed', utc=True, errors='raise').isna().any():
            raise ValueError('Review date is required')
    with connect(db_name) as c:
        run_id = c.execute('''INSERT INTO ingestion_batches
          (batch_id,app_name,status,requested_count,request_lang,request_country,stop_reason)
          VALUES (?,?,'RUNNING',?,?,?,?)''',
          (batch_id,app_name,requested_count,lang,country,df.attrs.get('stop_reason','offline'))).lastrowid
        c.execute('''INSERT INTO apps(app_name,platform,category,store_url) VALUES (?,'Android',?,?)
                     ON CONFLICT(app_name) DO NOTHING''',(app_name,category,store_url))
        app_id = c.execute('SELECT app_id FROM apps WHERE app_name=?',(app_name,)).fetchone()[0]
        inserted = 0
        columns = RAW_COLUMNS + ['clean_text','word_count','is_low_signal','is_duplicate','is_english_flag','is_clean_baseline']
        for row in df.to_dict('records'):
            existing = c.execute('SELECT app_id FROM reviews WHERE store_review_id=?',(row['store_review_id'],)).fetchone()
            if existing and existing[0] != app_id:
                raise ValueError('Review ID belongs to a different app')
            values = [None if pd.isna(row[k]) else (int(row[k]) if k in ['rating','thumbs_up_count','word_count','is_low_signal','is_duplicate','is_english_flag','is_clean_baseline'] else row[k]) for k in columns]
            inserted += c.execute(f'''INSERT INTO reviews(app_id,run_id,{','.join(columns)})
              VALUES ({','.join('?' for _ in range(len(columns)+2))})
              ON CONFLICT(store_review_id) DO NOTHING''',[app_id,run_id]+values).rowcount
        # Recompute text duplicates across the entire app, including earlier runs.
        # Preserve raw records; only derived quality flags change.
        c.execute('''UPDATE reviews SET is_duplicate = CASE WHEN clean_text<>'' AND
          clean_text IN (SELECT clean_text FROM reviews WHERE app_id=? GROUP BY clean_text HAVING count(*)>1)
          THEN 1 ELSE 0 END WHERE app_id=?''',(app_id,app_id))
        c.execute('''UPDATE reviews SET is_clean_baseline =
          CASE WHEN is_duplicate=0 AND is_low_signal=0 AND is_english_flag=1 THEN 1 ELSE 0 END
          WHERE app_id=?''',(app_id,))
        c.execute('''UPDATE ingestion_batches SET total_scraped=?, rows_inserted=?,
          duplicates_skipped=?,runtime_seconds=?,status='SUCCESS' WHERE run_id=?''',
          (len(df),inserted,len(df)-inserted,runtime_seconds,run_id))
    LOG.info('load app=%s inserted=%s skipped=%s', app_name, inserted, len(df)-inserted)
    return run_id


def run_app(app_name, package, category, db_name, target=100, **options):
    init_db(db_name)
    batch = str(uuid.uuid4()); start = time.monotonic()
    try:
        raw = extract_android_reviews(app_name,package,target,**options)
        clean = transform_data(raw)
        return load_to_sqlite(clean,app_name,category,
            f'https://play.google.com/store/apps/details?id={package}',
            time.monotonic()-start,batch,db_name,requested_count=target,
            lang=options.get('lang','en'),country=options.get('country','us'))
    except Exception as error:
        with connect(db_name) as c:
            c.execute('''INSERT INTO ingestion_batches
              (batch_id,app_name,status,runtime_seconds,error_message,requested_count,request_lang,request_country)
              VALUES (?,?,'FAILED',?,?,?,?,?)''',
              (batch,app_name,time.monotonic()-start,type(error).__name__,target,
               options.get('lang','en'), options.get('country','us')))
        LOG.exception('Failed app=%s',app_name)
        raise



def rebuild_quality(db_name):
    """Back up and recompute derived flags in an existing snapshot; retain raw history."""
    path = Path(db_name).resolve(strict=True)
    backup = path.with_name(path.name + '.backup-' + uuid.uuid4().hex + '.sqlite')
    source = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)
    destination = sqlite3.connect(backup)
    try:
        source.backup(destination)
    finally:
        source.close()
        destination.close()
    init_db(str(path))
    with connect(str(path)) as c:
        df = pd.read_sql_query('SELECT * FROM reviews', c)
        for _, part in df.groupby('app_id'):
            clean = transform_data(part)
            for row in clean.to_dict('records'):
                c.execute("""UPDATE reviews SET clean_text=?, word_count=?, is_duplicate=?,
                  is_low_signal=?,is_english_flag=?,is_clean_baseline=? WHERE internal_id=?""",
                  (row['clean_text'], int(row['word_count']), int(row['is_duplicate']),
                   int(row['is_low_signal']), int(row['is_english_flag']),
                   int(row['is_clean_baseline']), row['internal_id']))
    print(f'Updated derived flags; untouched snapshot backup: {backup}')
    return backup


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild-quality',action='store_true',help='Back up and recompute flags offline')
    parser.add_argument('--live',action='store_true',help='Use only with permitted source access')
    parser.add_argument('--package'); parser.add_argument('--app-name'); parser.add_argument('--category',default='Unverified')
    parser.add_argument('--db',default='play_store.db'); parser.add_argument('--target',type=int,default=100)
    parser.add_argument('--max-pages',type=int,default=1); parser.add_argument('--sleep-seconds',type=float,default=2)
    parser.add_argument('--lang',default='en'); parser.add_argument('--country',default='us')
    args=parser.parse_args()
    if args.rebuild_quality:
        if args.live: parser.error('Choose rebuild or live collection')
        rebuild_quality(args.db)
        return
    if not args.live or not args.package or not args.app_name:
        parser.error('Live access requires --live, --package and --app-name; use pytest for offline checks')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    run_app(args.app_name,args.package,args.category,args.db,args.target,
            max_pages=args.max_pages,sleep_seconds=args.sleep_seconds,lang=args.lang,country=args.country)


if __name__=='__main__':
    main()
