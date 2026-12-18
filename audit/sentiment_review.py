"""Select on earlier retail validation only, freeze, then score later text and AI holdout."""
import json
import re
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
from expanded_retail import ROOT, read_source, window

sys.path.insert(0,str(ROOT))
from android_pipeline import normalize, is_english

OUT = ROOT/'outputs/evidence-review'
PILOT = ROOT/'outputs/verified-retail'
CLASSES = ['negative','neutral','positive']
MAP = {1:'negative',2:'negative',3:'neutral',4:'positive',5:'positive'}
RATING_WORDS = re.compile(r"\b(?:[0-5]|zero|one|two|three|four|five)\s*[- ]?\s*(?:stars?|out of (?:five|5))\b")


def features(name):
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=65000)
    if name=='word_lr':
        return make_pipeline(words,LogisticRegression(max_iter=500,class_weight='balanced',random_state=42))
    chars=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=55000)
    weight='balanced' if name=='hybrid_balanced' else None
    return make_pipeline(FeatureUnion([('words',words),('chars',chars)]),
                         LinearSVC(C=1,class_weight=weight,random_state=42))


def scored(y,pred,order):
    report=classification_report(y,pred,labels=order,output_dict=True,zero_division=0)
    return dict(n=len(y),accuracy=float((y==pred).mean()),macro_f1=report['macro avg']['f1-score'],
                classes={k:report[k] for k in order},matrix=confusion_matrix(y,pred,labels=order).tolist())


def load_sets():
    with sqlite3.connect((ROOT/'data/aug05-baseline.db').as_uri()+'?mode=ro',uri=True) as c:
        d=pd.read_sql_query('select app_name,store_review_id,review_date,rating,raw_text from reviews join apps using(app_id)',c)
    d['key']=d.app_name+':'+d.store_review_id
    d['text']=d.raw_text.map(normalize); d['date']=pd.to_datetime(d.review_date);d['y']=d.rating.map(MAP)
    d['x']=d.text.str.replace(RATING_WORDS,'rating',regex=True)
    idx=json.loads((PILOT/'split_keys.json').read_text())
    hold=set(json.loads((PILOT/'reserved_keys.json').read_text()))
    test=d[d.key.isin(idx['test'])].copy()
    original_train=d[d.key.isin(idx['train'])].sort_values('date')
    cut=original_train.date.iloc[int(.8*len(original_train))]
    extra=d[~d.app_name.isin(['Amazon','eBay']) & ~d.duplicated(['app_name','text'],keep=False)
            & d.text.str.split().str.len().ge(3) & (d.date<test.date.min())].copy()
    english=lru_cache(None)(is_english)
    extra=extra[extra.text.map(english)]
    pool=pd.concat([original_train,extra]).sort_values(['date','key'])
    blocked=set(d.loc[d.key.isin(hold)|d.key.isin(idx['test']),'x'])
    pool=pool[~pool.x.isin(blocked)].drop_duplicates('x')
    val=original_train[original_train.date.ge(cut)&~original_train.x.isin(blocked)].drop_duplicates('x')
    train=pool[(pool.date<cut)&~pool.x.isin(val.x)]
    assert set(train.x).isdisjoint(val.x) and set(pool.x).isdisjoint(test.x)
    recent,_=read_source('amazon-shopping-daily.zip',False)
    recent=window(recent,'2026-12-01','2026-12-18')
    recent['text']=recent.content.map(normalize);recent['x']=recent.text.str.replace(RATING_WORDS,'rating',regex=True)
    recent=recent[~recent.reviewId.isin(d.store_review_id)&~recent.x.isin(d.x)
                  & ~recent.duplicated('x',keep=False)&recent.text.str.split().str.len().ge(3)]
    recent=recent[recent.text.map(english)].copy();recent['y']=recent.score.map(MAP)
    blind=pd.read_csv(PILOT/'human_annotation.csv',keep_default_na=False).merge(pd.read_csv(PILOT/'ai_blind_labels.csv')[['key','label']].rename(columns={'label':'y'}),on='key')
    blind['text']=blind.raw_text.map(normalize);blind['x']=blind.text.str.replace(RATING_WORDS,'rating',regex=True)
    return train,val,pool,test,recent,blind[blind.y!='uncertain']


def main():
    train,val,pool,test,recent,blind=load_sets()
    results={}
    for task,order in [('three',CLASSES),('two',['negative','positive'])]:
        t,v,p=(s[s.y.isin(order)] for s in (train,val,pool))
        dev={}
        for spec in ['word_lr','hybrid_balanced','hybrid_plain']:
            model=features(spec).fit(t.x,t.y)
            dev[spec]=scored(v.y,model.predict(v.x),order)
        winner=max(dev,key=lambda k:dev[k]['macro_f1'])
        model=features(winner).fit(p.x,p.y)
        joblib.dump(model,OUT/f'sentiment_{task}.joblib')
        res=dict(classes=order,selected=winner,validation=dev,train_n=len(t),refit=p.y.value_counts().to_dict())
        for name,s in [('pilot',test),('december',recent),('ai',blind)]:
            g=s[s.y.isin(order)]
            res[name]=scored(g.y,model.predict(g.x),order)
            res[name]['eligible_before_label_filter']=len(s)
            old=joblib.load(PILOT/'model.joblib')
            if task=='three':
                old_pred=old.predict(g.text)
            else:
                # Same binary task and exact same rows. Suppress the old model's
                # middle class, then choose its higher probability extreme.
                scores=pd.DataFrame(old.predict_proba(g.text),columns=old.classes_)
                old_pred=scores[order].idxmax(axis=1).to_numpy()
            res[name+'_old']=scored(g.y,old_pred,order)
            res[name+'_majority']=scored(g.y,[p.y.value_counts().idxmax()]*len(g),order)
        results[task]=res
    (OUT/'sentiment.json').write_text(json.dumps(results,indent=2))
    print([(k,v['selected'],v['december']['accuracy'],v['december']['macro_f1']) for k,v in results.items()])


if __name__=='__main__':main()
