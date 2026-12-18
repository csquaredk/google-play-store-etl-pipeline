"""Compare locked text-only AI annotations with the frozen retail baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
import unicodedata

ORDER = ['negative', 'neutral', 'positive']
LABEL_HASH = '5c641c2ea37eec5e307b615b2153a5162a6b71a25f391729da22bb11d1102084'


def compare(folder):
    label_file = folder / 'ai_blind_labels.csv'
    if hashlib.sha256(label_file.read_bytes()).hexdigest() != LABEL_HASH:
        raise ValueError('AI labels do not match the pre-prediction lock')
    labels = pd.read_csv(label_file, keep_default_na=False)
    sample = pd.read_csv(folder / 'human_annotation.csv', usecols=['key','raw_text'], keep_default_na=False)
    reserved = set(json.loads((folder / 'reserved_keys.json').read_text()))
    split = json.loads((folder / 'split_keys.json').read_text())
    if set(labels.key) != reserved or set(sample.key) != reserved or reserved.intersection(split['train'] + split['test']):
        raise ValueError('Holdout mismatch or split overlap')
    records = labels.merge(sample, on='key', validate='one_to_one')
    model_file = folder / 'model.joblib'
    model = joblib.load(model_file)
    texts = records.raw_text.map(lambda s: ' '.join(unicodedata.normalize('NFKC',s).casefold().split()))
    records['prediction'] = model.predict(texts)
    known = records[records.label != 'uncertain']
    result = dict(label_sha256=LABEL_HASH, model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                  order=ORDER, ai_counts=records.label.value_counts().to_dict(),
                  model_counts=records.prediction.value_counts().to_dict(),
                  comparable=len(known), agreements=int((known.label == known.prediction).sum()),
                  kappa=cohen_kappa_score(known.label,known.prediction,labels=ORDER),
                  report=classification_report(known.label,known.prediction,labels=ORDER,output_dict=True,zero_division=0),
                  matrix=confusion_matrix(known.label,known.prediction,labels=ORDER).tolist())
    records[['blind_id','key','label','prediction']].to_csv(folder/'ai_blind_comparison.csv',index=False)
    (folder/'ai_blind_evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    print(records[records.label!=records.prediction][['blind_id','label','prediction']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    compare(parser.parse_args().run)
