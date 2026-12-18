"""Inspect an existing database without creating or changing it."""
import argparse
import sqlite3
from pathlib import Path
import pandas as pd


def peek_database(db_name='play_store.db'):
    path=Path(db_name).resolve(strict=True)
    conn=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:
        telemetry=pd.read_sql_query('SELECT * FROM ingestion_batches ORDER BY run_id DESC LIMIT 20',conn)
        sample=pd.read_sql_query('''SELECT a.app_name,r.rating,r.clean_text,r.review_date
          FROM reviews r JOIN apps a USING(app_id) WHERE r.is_clean_baseline=1
          ORDER BY r.internal_id LIMIT 5''',conn)
    finally:
        conn.close()
    print('=== LATEST 20 APP RUNS ==='); print(telemetry.to_string(index=False))
    print('=== HIGH INFORMATION SAMPLE ==='); print(sample.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--db',default='play_store.db')
    peek_database(parser.parse_args().db)
