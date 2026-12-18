"""Synthetic fixtures test mechanics only; they provide no business/model evidence."""
import json
import pandas as pd
import pytest
import feedback_poc as f


def test_human_holdout_and_time_leakage():
    rows=[]
    for i in range(10):
        rows.append(dict(key=str(i),clean_text=f'text {i}',review_date=f'2026-07-{i+1:02}',is_clean_baseline=True,label='positive'))
    rows[0]['clean_text']='reserved duplicate'
    rows[3]['clean_text']='reserved duplicate'
    rows[1]['clean_text']='train test overlap'
    rows[9]['clean_text']='train test overlap'
    df=pd.DataFrame(rows)
    train,test=f.split_for_training(df,['0'])
    assert 'reserved duplicate' not in set(train.clean_text)|set(test.clean_text)
    assert not set(train.clean_text)&set(test.clean_text)
    assert train.review_date.max()<test.review_date.min()


def test_incomplete_human_labels_refused(tmp_path):
    blind=pd.DataFrame([dict(key='a',app_name='Test',raw_text='Broken checkout',label='')])
    blind.to_csv(tmp_path/'human_annotation.csv',index=False)
    with pytest.raises(ValueError,match='Complete all labels'):
        f.evaluate_human(tmp_path,tmp_path/'human_annotation.csv')


def test_missing_real_snapshot_is_not_created(tmp_path):
    path=tmp_path/'absent.db'
    with pytest.raises(FileNotFoundError): f.read_snapshot(path,['Amazon'])
    assert not path.exists()


def test_model_end_to_end_on_synthetic_only(tmp_path,monkeypatch):
    # Enough distinct templates to test fitting, temporal evaluation and artifact handling.
    rows=[]
    for i in range(180):
        label=f.LABELS[i%3]
        rows.append(dict(key=str(i),clean_text=f'{label} shopping experience example number {i}',
            raw_text=f'{label} shopping experience example number {i}',
            review_date=f'{i:04}',is_clean_baseline=True,label=label))
    source=tmp_path/'synthetic_source'; source.write_text('SYNTHETIC TEST ONLY')
    out=tmp_path/'run'; out.mkdir()
    f.write_json(out/'manifest.json',dict(source_sha256=f.hashlib.sha256(source.read_bytes()).hexdigest(),apps=['Test']))
    f.write_json(out/'reserved_keys.json',['0','1','2'])
    df=pd.DataFrame(rows); monkeypatch.setattr(f,'read_snapshot',lambda *args:df)
    f.train_model(source,['Test'],out)
    split=json.loads((out/'split_keys.json').read_text())
    assert not {'0','1','2'} & (set(split['train'])|set(split['test']))
    assert (out/'model.joblib').exists()
    reserved=df.iloc[:3][['key','raw_text']].assign(app_name='Test',label='')
    reserved.to_csv(out/'human_annotation.csv',index=False)
    annotated=reserved.copy(); annotated['label']=f.LABELS
    annotated.to_csv(out/'completed.csv',index=False)
    f.evaluate_human(out,out/'completed.csv')
    result=json.loads((out/'human_evaluation.json').read_text())
    assert result['n_evaluated']==3
    with pytest.raises(ValueError,match='already exists'): f.train_model(source,['Test'],out)
