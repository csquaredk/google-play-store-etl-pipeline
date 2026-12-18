"""Evaluate the frozen pilot model on later Amazon reviews with no exact text overlap."""
import json
import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from expanded_retail import ROOT, OUT, read_source, window

sys.path.insert(0,str(ROOT))
from android_pipeline import normalize, is_english


def run():
    with sqlite3.connect((ROOT/'data/aug05-baseline.db').as_uri()+'?mode=ro',uri=True) as db:
        pilot=pd.read_sql_query("""SELECT store_review_id,raw_text FROM reviews JOIN apps USING(app_id)
                                WHERE app_name IN ('Amazon','eBay')""",db)
    recent,_=read_source('amazon-shopping-daily.zip',False)
    recent=window(recent,'2026-09-01','2026-12-01')
    recent=recent[~recent.reviewId.isin(pilot.store_review_id)].copy()
    keys=recent.content.map(normalize)
    eligible=(keys.str.split().str.len().ge(3) & ~keys.duplicated(keep=False)
              & ~keys.isin(pilot.raw_text.map(normalize)))
    texts=keys[eligible]
    texts=texts[texts.map(is_english)]
    labels=['negative','neutral','positive']
    y=recent.loc[texts.index,'score'].map({1:'negative',2:'negative',3:'neutral',4:'positive',5:'positive'})
    pred=joblib.load(ROOT/'outputs/verified-retail/model.joblib').predict(texts)
    result=dict(n=len(y),target='rating bands',order=labels,accuracy=accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,labels=labels,average='macro'),confusion=confusion_matrix(y,pred,labels=labels).tolist(),
                training_majority_accuracy=(y=='negative').mean(),training_majority_macro_f1=f1_score(y,['negative']*len(y),labels=labels,average='macro'))
    (OUT/'later_amazon_model.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':run()
