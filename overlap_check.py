"""Sensitivity check for near-identical reviews after exact duplicate removal."""
import re
from collections import defaultdict, Counter
from external_benchmark import inputs,DATA,OUT
import pandas as pd


def shingles(text):
    t = re.findall(r'\w+',text.casefold())
    return set(zip(t,t[1:],t[2:],t[3:],t[4:]))


def audit():
    source=pd.read_csv(DATA/'processed/airlines_clean.csv',usecols=['review_id','text'])
    index=defaultdict(list)
    sizes={}
    for rid,text in source.itertuples(index=False):
        grams=shingles(text)
        sizes[rid]=len(grams)
        for gram in grams:
            index[gram].append(rid)
    matches=[]
    for row in inputs('reviews').itertuples():
        grams=shingles(row.text)
        shared=Counter(r for g in grams for r in index.get(g,()))
        for rid,n in shared.items():
            score=n/(len(grams)+sizes[rid]-n)
            if score>=.80:
                matches.append((row.review_id,rid,score))
    df=pd.DataFrame(matches,columns=['review_id','multiairline_id','jaccard'])
    df.to_csv(OUT/'similar_reviews.csv',index=False)
    print(len(df),'near matches in',df.review_id.nunique(),'external reviews')


if __name__=='__main__':
    audit()
