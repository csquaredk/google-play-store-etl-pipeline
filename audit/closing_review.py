"""Prepare text-only review packs and score locked AI labels against frozen models."""
import argparse
import hashlib
import json
import sqlite3

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from aftersales_model import CANDIDATE
from discovery_followup import ADDITIONS, DISCOVERY, ROUTING, TOPICS
from expanded_retail import ROOT, read_source, window
from sentiment_review import RATING_WORDS, is_english, normalize

OUT = ROOT / 'outputs/closing-review'
MODELS = ROOT / 'outputs/evidence-review'
AUDIT = ROOT / 'audit'
FIELDS = {'sentiment': ['sentiment'], 'business': ['refund', 'return_pickup', 'discovery', 'other_issue']}
OPTIONS = {'sentiment': {'negative', 'neutral', 'positive', 'uncertain'},
           'refund': {'0', '1'}, 'return_pickup': {'0', '1'},
           'discovery': {'negative', 'positive', 'mixed', 'mention', 'none'}}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sentiment_sample():
    full, _ = read_source('amazon-shopping-daily.zip', False)
    g = window(full, '2026-08-06', '2026-09-01')
    uri = (ROOT / 'data/aug05-baseline.db').as_uri() + '?mode=ro'
    with sqlite3.connect(uri, uri=True) as db:
        old = pd.read_sql_query('SELECT store_review_id, raw_text FROM reviews', db)
    def features(series):
        return series.map(normalize).str.replace(RATING_WORDS, 'rating', regex=True)
    g['x'] = features(g.content)
    g = g[~g.reviewId.isin(old.store_review_id) & ~g.x.isin(features(old.raw_text))
          & ~g.x.duplicated(keep=False) & g.x.str.split().str.len().ge(3)]
    g = g[g.content.map(is_english)].sort_values('reviewId')
    return g.sample(40, random_state=4096).assign(stratum='Aug-Amazon', pool=len(g))


def business_sample():
    full, _ = read_source('shopping-app-kaggle.zip', True)
    hist = window(full, '2023-08-01', '2024-08-01')
    hist['x'] = hist.content.str.normalize('NFKC').str.casefold().str.split().str.join(' ')
    reviewed = set()
    for file, col in [('aftersales_ai_labels.csv', 'locked_id'), ('journey_ai_codes.csv', 'fingerprint'),
                      ('journey_routing_ai_check.csv', 'fingerprint')]:
        reviewed.update(pd.read_csv(AUDIT / file)[col])
    old = hist.date.lt('2024-06-01') | hist.reviewId.map(lambda s: digest(s.encode())).isin(reviewed)
    g = hist[~old & ~hist.x.isin(hist.loc[old, 'x']) & hist.x.str.split().str.len().ge(3)].copy()
    g = g.sort_values(['date', 'app', 'reviewId']).drop_duplicates('x')
    lo, hi = g.score.le(2), g.score.ge(4)
    gate = lo & g.x.str.contains(CANDIDATE)
    discovery = g.x.str.contains('|'.join(DISCOVERY.values()))
    any_route = g.x.str.contains('|'.join((TOPICS | ADDITIONS | DISCOVERY | ROUTING).values()))
    pred = pd.DataFrame(False, index=g.index, columns=['refund', 'pickup'])
    pred.loc[gate, :] = joblib.load(MODELS / 'aftersales.joblib').predict(g.loc[gate, 'x']).astype(bool)
    masks = {'pickup_flag': pred.pickup, 'refund_flag_only': pred.refund & ~pred.pickup,
             'candidate_neither': gate & ~pred.any(axis=1), 'no_route': lo & ~gate & ~any_route,
             'discovery_low': ~gate & lo & discovery, 'discovery_high': hi & discovery}
    parts = []
    for i, (group, mask) in enumerate(masks.items()):
        pool = g[mask].sort_values(['app', 'reviewId'])
        parts.append(pool.sample(8, random_state=6800+i).assign(stratum=group, pool=len(pool)))
    return pd.concat(parts)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for kind, frame in [('sentiment', sentiment_sample()), ('business', business_sample())]:
        rows = frame.sample(frac=1, random_state=9812).reset_index(drop=True)
        assert rows.reviewId.is_unique and rows.x.is_unique
        rows['id'] = [f'{kind[0].upper()}{n:02d}' for n in range(1, len(rows)+1)]
        rows[['id', 'reviewId', 'app', 'score', 'date', 'stratum', 'pool']].to_csv(OUT / f'{kind}_key.csv', index=False)
        pack = rows[['id', 'content']].assign(**{k: '' for k in FIELDS[kind]})
        pack.to_csv(OUT / f'{kind}_blind.csv', index=False)


def compare():
    result = {}
    for kind in FIELDS:
        path = OUT / f'{kind}_blind.csv'
        labels = AUDIT / f'closing_{kind}_ai.csv'
        lock = json.loads((AUDIT / 'closing_lock.json').read_text())
        for obj in [path, labels, OUT / f'{kind}_key.csv']:
            assert digest(obj.read_bytes()) == lock[obj.name], obj
        raw = pd.read_csv(path, keep_default_na=False)
        truth = pd.read_csv(labels, dtype=str, keep_default_na=False)
        key = pd.read_csv(OUT / f'{kind}_key.csv')
        assert set(raw.id) == set(truth.id) == set(key.id)
        g = raw[['id','content']].merge(truth, on='id', validate='1:1').merge(key, on='id', validate='1:1')
        for field in FIELDS[kind]:
            assert g[field].str.strip().ne('').all()
            if field in OPTIONS:
                assert set(g[field]) <= OPTIONS[field]
        if kind == 'sentiment':
            x = g.content.map(normalize).str.replace(RATING_WORDS, 'rating', regex=True)
            for task, order in [('two',['negative','positive']), ('three',['negative','neutral','positive'])]:
                g[task] = joblib.load(MODELS / f'sentiment_{task}.joblib').predict(x)
                s = g[g.sentiment.isin(order)]
                result[task] = dict(order=order, n=len(s), correct=int(s.sentiment.eq(s[task]).sum()),
                    matrix=confusion_matrix(s.sentiment,s[task],labels=order).tolist(),
                    macro_f1=float(f1_score(s.sentiment,s[task],labels=order,average='macro',zero_division=0)))
        else:
            x = g.content.str.normalize('NFKC').str.casefold().str.split().str.join(' ')
            gate = g.score.le(2) & x.str.contains(CANDIDATE)
            g[['pred_refund','pred_return_pickup']] = 0
            g.loc[gate,['pred_refund','pred_return_pickup']] = joblib.load(MODELS/'aftersales.joblib').predict(x[gate]).astype(int)
            for col in ['refund','return_pickup']:
                result[col] = confusion_matrix(g[col].astype(int), g['pred_'+col],labels=[0,1]).tolist()
            g['discovery_hit'] = x.str.contains('|'.join(DISCOVERY.values()))
            result['discovery'] = pd.crosstab(g.discovery_hit, g.discovery).to_dict()
        g.to_csv(OUT / f'{kind}_joined.csv', index=False)
    (OUT/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare','compare'])
    (prepare if parser.parse_args().stage == 'prepare' else compare)()
