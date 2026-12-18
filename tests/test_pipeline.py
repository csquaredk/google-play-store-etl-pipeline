import sqlite3
from unittest.mock import Mock
import pandas as pd
import pytest
import android_pipeline as p


def frame(ids=('one', 'two'), texts=('The checkout fails every time', 'The checkout fails every time')):
    return pd.DataFrame([dict(store_review_id=i, rating=1, review_date='2026-07-01', app_version='1', language_code='en', raw_text=t, thumbs_up_count=0) for i,t in zip(ids,texts)])


def test_duplicate_text_flag():
    df=p.transform_data(frame())
    assert df.is_duplicate.tolist()==[True, True]
    assert not df.is_clean_baseline.any()


def test_extract_errors_are_not_success(monkeypatch):
    monkeypatch.setattr(p,'reviews',Mock(side_effect=RuntimeError('offline simulated failure')))
    with pytest.raises(Exception):
        p.extract_android_reviews('Test','test',1)


def test_repeat_and_incremental(tmp_path):
    db=str(tmp_path/'test.db'); p.init_db(db)
    df=p.transform_data(frame(('one',),('The checkout fails every time',)))
    for batch in ('first','repeat'):
        p.load_to_sqlite(df,'Test','E-Commerce','test',.1,batch,db)
    new=p.transform_data(frame(('one','new'),('The checkout fails every time','Delivery was quick and reliable')))
    p.load_to_sqlite(new,'Test','E-Commerce','test',.1,'incremental',db)
    with sqlite3.connect(db) as c:
        assert c.execute('select count(*) from reviews').fetchone()[0]==2
        assert c.execute('select rows_inserted from ingestion_batches order by run_id').fetchall()==[(1,),(0,),(1,)]
        assert c.execute('pragma foreign_key_check').fetchall()==[]


def test_invalid_rows_rejected_atomically(tmp_path):
    db=str(tmp_path/'test.db'); p.init_db(db)
    df=p.transform_data(frame(('one',),('A reasonably useful sentence',)))
    df.loc[0,'rating']=8
    with pytest.raises((ValueError,sqlite3.IntegrityError)):
        p.load_to_sqlite(df,'Test','Test','test',.1,'bad',db)
    with sqlite3.connect(db) as c:
        assert c.execute('select count(*) from reviews').fetchone()[0]==0


def review(rid='one', text='Checkout is broken every time'):
    return dict(reviewId=rid, score=1, at='2026-07-01', content=text, thumbsUpCount=0)


def test_end_token_does_not_restart(monkeypatch):
    mock=Mock(return_value=([review()],None)); monkeypatch.setattr(p,'reviews',mock)
    out=p.extract_android_reviews('Test','test',100,sleep_seconds=0)
    assert len(out)==1 and mock.call_count==1
    assert out.attrs['stop_reason']=='exhausted'
    assert mock.call_args.kwargs['count']==100


def test_repeated_page_and_page_cap(monkeypatch):
    mock=Mock(return_value=([review()], 'token')); monkeypatch.setattr(p,'reviews',mock)
    out=p.extract_android_reviews('Test','test',100,max_pages=8,sleep_seconds=0)
    assert mock.call_count==2 and out.attrs['stop_reason']=='no_progress'
    mock=Mock(side_effect=[([review('1')],'a'),([review('2')],'b')]); monkeypatch.setattr(p,'reviews',mock)
    out=p.extract_android_reviews('Test','test',100,max_pages=2,sleep_seconds=0)
    assert len(out)==2 and out.attrs['stop_reason']=='page_limit'


def test_target_is_respected(monkeypatch):
    mock=Mock(return_value=([review('1'),review('2')],None)); monkeypatch.setattr(p,'reviews',mock)
    assert len(p.extract_android_reviews('Test','test',1))==1
    assert mock.call_args.kwargs['count']==1


def test_failure_is_durable(tmp_path,monkeypatch):
    db=str(tmp_path/'test.db'); monkeypatch.setattr(p,'reviews',Mock(side_effect=RuntimeError('simulated')))
    with pytest.raises(RuntimeError): p.run_app('Test','test','Test',db,1)
    with sqlite3.connect(db) as c:
        assert c.execute('select status,error_message from ingestion_batches').fetchall()==[('FAILED','RuntimeError')]
        assert c.execute('select count(*) from reviews').fetchone()[0]==0


def test_duplicate_text_across_runs(tmp_path):
    db=str(tmp_path/'test.db'); p.init_db(db)
    for i in ['one','two']:
        p.load_to_sqlite(p.transform_data(frame((i,),('Checkout fails on every purchase',))), 'Test','Test','test',.1,i,db)
    with sqlite3.connect(db) as c:
        assert c.execute('select is_duplicate,is_clean_baseline from reviews').fetchall()==[(1,0),(1,0)]
        assert c.execute('select count(*) from raw_reviews').fetchone()[0]==2
        assert c.execute('select count(*) from high_information_reviews').fetchone()[0]==0


def test_foreign_keys_enforced(tmp_path):
    db=str(tmp_path/'test.db'); p.init_db(db)
    with p.connect(db) as c:
        assert c.execute('pragma foreign_keys').fetchone()[0]==1
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("insert into reviews(app_id,run_id,store_review_id,rating) values (999,999,'bad',1)")


def test_transform_preserves_raw_and_unicode():
    raw=frame(('a','b'),('Ｃｈｅｃｋｏｕｔ  IS broken',None)); before=raw.copy(deep=True)
    out=p.transform_data(raw)
    pd.testing.assert_frame_equal(raw,before)
    assert out.clean_text.tolist()==['checkout is broken','']
    assert out.is_low_signal.tolist()==[False,True]


def test_read_only_query_missing_file(tmp_path):
    import query_database as q
    db=tmp_path/'missing.db'
    with pytest.raises((FileNotFoundError,sqlite3.OperationalError)): q.peek_database(str(db))
    assert not db.exists()


def test_backfill_keeps_original_snapshot_and_raw_rows(tmp_path):
    db=str(tmp_path/'test.db'); p.init_db(db)
    p.load_to_sqlite(p.transform_data(frame()),'Test','Test','test',.1,'initial',db)
    with sqlite3.connect(db) as c:
        c.execute('update reviews set is_duplicate=0,is_clean_baseline=1')
    backup=p.rebuild_quality(db)
    with sqlite3.connect(backup) as c:
        assert c.execute('select sum(is_duplicate) from reviews').fetchone()[0]==0
    with sqlite3.connect(db) as c:
        assert c.execute('select sum(is_duplicate) from reviews').fetchone()[0]==2
        assert c.execute('select count(*) from reviews').fetchone()[0]==2


def test_additive_legacy_initialization_preserves_rows(tmp_path):
    db=str(tmp_path/'test.db'); p.init_db(db)
    # Remove newly introduced views/indexes/columns to simulate the legacy schema.
    with sqlite3.connect(db) as c:
        for col in ['error_message','requested_count','request_lang','request_country','stop_reason']:
            c.execute(f'alter table ingestion_batches drop column {col}')
        c.execute("insert into apps(app_name) values ('Legacy')")
    p.init_db(db); p.init_db(db)
    with sqlite3.connect(db) as c:
        assert c.execute('select app_name from apps').fetchall()==[('Legacy',)]
        assert 'error_message' in {row[1] for row in c.execute('pragma table_info(ingestion_batches)')}


def test_missing_review_date_rejected():
    df=frame(('one',),('A clear English sentence',))
    df.loc[0,'review_date']=None
    with pytest.raises(ValueError,match='date is required'): p.transform_data(df)


def test_timestamp_keeps_unknown_zone_and_converts_known_offset():
    df=frame(('a','b'),('good','bad'))
    df['review_date']=['2026-08-01 09:00:00','2026-08-01 09:00:00-07:00']
    assert p.transform_data(df).review_date.tolist()==[
        '2026-08-01 09:00:00','2026-08-01 16:00:00+00:00']
