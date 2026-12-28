"""Aggregate explicit targets without counting repeated words as extra passengers."""
import pandas as pd
import numpy as np
import json
from aspect_sentiment import DATA, OUT, REPORT, MODEL, REV, TERMS, LABELS, corpus

STATES = ['negative','mixed','neutral','positive']


def collapse(hits):
    counts = (hits.groupby(['review_id','aspect','sentiment']).size().unstack(fill_value=0)
              .reindex(columns=LABELS,fill_value=0).reset_index())
    pos, neg = counts.positive.gt(0), counts.negative.gt(0)
    counts['sentiment'] = np.select([pos & neg,neg,pos],['mixed','negative','positive'],default='neutral')
    return counts


def summarize(pairs,cols):
    d = pairs.groupby(cols+['sentiment']).size().unstack(fill_value=0).reindex(columns=STATES,fill_value=0)
    d['reviews'] = d.sum(axis=1)
    for label in STATES:
        d[label+'_pct'] = 100*d[label]/d.reviews
    return d.reset_index().sort_values('reviews',ascending=False)


def build():
    REPORT.mkdir(exist_ok=True,parents=True)
    meta = json.loads((OUT/'model.json').read_text())
    if meta['terms']!=TERMS or meta['revision']!=REV or meta['model']!=MODEL:
        raise ValueError('The saved predictions use different rules or model. Rebuild them first.')
    hits = pd.read_csv(OUT/'mentions.csv',keep_default_na=False)
    s = corpus()
    source = s.set_index('sentence_id')
    assert hits.sentence_id.map(source.review_id).equals(hits.review_id)
    assert hits.sentence_id.map(source.sentence).equals(hits.sentence)
    assert all(r.sentence[r.start:r.end]==r.target for r in hits.itertuples())
    assert hits.sentiment.equals(hits[LABELS].idxmax(axis=1)) and np.allclose(hits[LABELS].sum(axis=1),1)
    assert hits.aspect.isin(TERMS).all()
    reviews = pd.read_csv(DATA/'processed/airlines_clean.csv',usecols=['review_id','airline','review_date'])
    reviews = reviews[reviews.review_id.isin(s.review_id)]
    pairs = collapse(hits).merge(reviews,on='review_id',validate='many_to_one')
    assert not pairs.duplicated(['review_id','aspect']).any()
    pairs['year'] = pairs.review_date.str[:4]
    pairs.to_csv(OUT/'review_aspects.csv',index=False)
    summary = summarize(pairs,['aspect'])
    summary['mention_pct'] = 100*summary.reviews/len(reviews)
    airline = summarize(pairs,['airline','aspect'])
    airline['airline_reviews'] = airline.airline.map(reviews.airline.value_counts())
    airline['mention_pct'] = 100*airline.reviews/airline.airline_reviews
    annual = summarize(pairs,['year','aspect'])
    for name,table in [('summary',summary),('airline',airline),('annual',annual)]:
        table.round(3).to_csv(REPORT/f'{name}.csv',index=False)
    coverage = dict(reviews=len(reviews),matched_reviews=hits.review_id.nunique(),
                    sentences=len(s),matched_sentences=hits.sentence_id.nunique(),mentions=len(hits),
                    review_aspects=len(pairs),multi_aspect_sentences=int((hits.groupby('sentence_id').aspect.nunique()>1).sum()))
    (REPORT/'coverage.json').write_text(json.dumps(coverage,indent=2))
    # Blinded sample for checking extraction and polarity separately.
    audit = OUT/'aspect_audit.csv'
    if not audit.exists():
        sample = (hits.sample(frac=1,random_state=42).drop_duplicates(['aspect','review_id'])
                  .groupby('aspect').head(10)[['sentence_id','sentence','aspect','target','start','end']])
        sample.assign(correct_target='',human_sentiment='',notes='').to_csv(audit,index=False,mode='x')
    return coverage,summary,airline,annual


if __name__=='__main__':
    info,table,_,_=build()
    print(info)
    print(table[['aspect','reviews','negative_pct','mixed_pct','neutral_pct','positive_pct']].round(1).to_string(index=False))
