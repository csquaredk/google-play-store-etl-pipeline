"""Weakly supervised multilabel classifier inside the English after-sales candidate set."""
import hashlib
import json
import re
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from expanded_retail import ROOT, read_source, window

OUT=ROOT/'outputs/evidence-review'
CANDIDATE=r'\b(?:returns?|returning|returned|refund\w*|money back|reimburse\w*|pick[ -]?up|picked up)\b'
# Training targets are high-specificity phrase matches; unmarked cases may still be positive.
MONEY=r"(?:not|never|no|still|yet|delay\w*|pending|waiting|refus\w*|deny|denied|wrong|partial|less|won.t|didn.t|hasn.t|haven.t|can.t).{0,45}(?:refund|money back)|(?:refund|money back).{0,45}(?:pending|delay|not receiv|never|taking|waiting|not credit|didn.t|hasn.t|denied|refused)"
PICK=r"(?:not|never|no one|nobody|delay\w*|refus\w*|reject\w*|failed|missed|cancel\w*|wait\w*|won.t|didn.t|hasn.t).{0,50}(?:pick[ -]?up|pick it up|pick up|picked up|collect)|(?:pick[ -]?up|picked up|pickup agent).{0,50}(?:cancel|delay|reject|refus|failed|never|not done|not happen)"
LABELS=['refund_problem','pickup_problem']


def dataset():
    d,_=read_source('shopping-app-kaggle.zip',True)
    d=window(d,'2023-08-01','2024-08-01')
    d['text']=d.content.str.normalize('NFKC').str.casefold().str.split().str.join(' ')
    d=d[d.score.le(2)&d.text.str.contains(CANDIDATE)&d.text.str.split().str.len().ge(3)].drop_duplicates('text')
    return d.sort_values(['date','app','reviewId'])


def evaluate(y,p):
    pr,rec,f,s=precision_recall_fscore_support(y,p,average=None,zero_division=0)
    return {k:dict(precision=a,recall=b,f1=c,support=int(n),predicted=int(p[:,i].sum()))
            for i,(k,a,b,c,n) in enumerate(zip(LABELS,pr,rec,f,s))}


def main(mode):
    d=dataset()
    train=d[d.date<'2024-06-01']; test=d[d.date>='2024-06-01']
    sample=test.sort_values(['app','reviewId']).sample(n=80,random_state=819).copy()
    sample['blind_id']=range(1,len(sample)+1)
    if mode=='prepare':
        sample[['blind_id','app','reviewId','content']].to_csv(OUT/'aspect_sample.csv',index=False)
        return
    if mode!='fit': raise ValueError(mode)
    annotations=pd.read_csv(ROOT/'audit/aftersales_ai_labels.csv')
    blind=sample.merge(annotations,on='blind_id',validate='one_to_one')
    assert len(blind)==80 and (blind.reviewId.map(lambda v:hashlib.sha256(v.encode()).hexdigest())==blind.locked_id).all()
    tags=lambda s:pd.DataFrame({k:s.str.contains(r) for k,r in zip(LABELS,[MONEY,PICK])})
    y=tags(train.text)
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),
                        MultiOutputClassifier(LogisticRegression(class_weight='balanced',max_iter=500,random_state=42)))
    model.fit(train.text,y)
    joblib.dump(model,OUT/'aftersales.joblib')
    pred=model.predict(blind.text)
    actual=blind[LABELS].to_numpy()
    result=dict(training=len(train),weak_positive_counts=y.sum().to_dict(),test_pool=len(test),
        tested=len(blind),classes=LABELS,rule=evaluate(actual,tags(blind.text).to_numpy()),
        model=evaluate(actual,pred),app_counts=blind.app.value_counts().to_dict())
    full=test[['app']].copy(); full[LABELS]=model.predict(test.text)
    full.groupby('app').agg(n=('app','size'),refund_predictions=('refund_problem','sum'),
                            pickup_predictions=('pickup_problem','sum')).to_csv(OUT/'aspect_counts.csv')
    (OUT/'aspect_metrics.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':main(sys.argv[1])
