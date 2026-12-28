"""Matched validation, internal test and Singapore transfer evaluation."""
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from external_benchmark import (ROOT,DATA,ART,TASKS,CLASSIC,TRANS,QWEN,OUT,REPORT,
                                MODES,LABELS,inputs,result_frame,prompt,REV)

TRAINED = CLASSIC+TRANS
DOMAINS = ['validation','test','Singapore']


def matched(task,domain,include_qwen=True):
    external = domain=='Singapore'
    if external:
        df=inputs(task)
    else:
        df=pd.read_csv(DATA/f'splits/{task}_{domain}.csv',keep_default_na=False)
        split = pd.read_csv(DATA/'splits/review_manifest.csv').set_index('review_id')
        assert split.loc[df.review_id,'split'].eq(domain).all()
    out=result_frame(df)
    ids=out.columns.tolist()
    assert out['review_id' if task=='reviews' else 'sentence_id'].is_unique
    assert out.label.isin(LABELS).all()
    def attach(path,model,col='prediction'):
        p=pd.read_csv(path,keep_default_na=False)
        assert p[ids].equals(out[ids]),f'Row mismatch in {path}'
        assert p[col].isin(LABELS).all()
        out[model]=p[col]
    if external:
        for name in CLASSIC+(['VADER'] if task=='reviews' else []):
            attach(OUT/task/'classic.csv',name,name)
        for name in TRANS:
            attach(OUT/task/f'{name}.csv',name,name)
    else:
        for name in CLASSIC:
            slug=name.lower().replace(' ','_')
            attach(ART/'traditional_ml'/task/f'{slug}.{domain}.csv',name)
        for name in TRANS:
            folder = ART/'bert' if name=='BERT' else ART/'transformers'/name
            attach(folder/task/f'{domain}.csv',name)
        if task=='reviews' and domain=='test':
            import nltk
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            from sentiment_labels import polarity
            nltk.data.path.insert(0,str(DATA/'nltk_data'))
            analyzer=SentimentIntensityAnalyzer()
            out['VADER']=[polarity(analyzer.polarity_scores(t)['compound']) for t in df.text]
    if domain!='validation' and include_qwen:
        folder = OUT/task if external else ART/'llm'/task
        ref = OUT/task/'inputs.csv' if external else DATA/f'splits/{task}_test.csv'
        for name,mode in zip(QWEN,MODES):
            meta=json.loads((folder/f'{mode}.json').read_text())
            assert meta['signature']==hashlib.sha256(ref.read_bytes()+(prompt(task,mode)+REV).encode()).hexdigest()
            attach(folder/f'{mode}.csv',name)
    if domain!='validation':
        out['Always positive']='positive'
    return out


def measures(task,domain,rows):
    summary,detail=[],[]
    for name in rows.columns.drop(['review_id','sentence_id','label'],errors='ignore'):
        y,pred=rows.label,rows[name]
        p,r,f,n=precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
        cm=confusion_matrix(y,pred,labels=LABELS)
        assert cm.sum()==len(rows)
        summary.append(dict(task=task,domain=domain,model=name,n=len(y),accuracy=cm.trace()/cm.sum(),
            macro_f1=f.mean(),weighted_f1=np.average(f,weights=n),negative_recall=r[0],
            neutral_precision=p[1],neutral_recall=r[1],neutral_f1=f[1],positive_recall=r[2]))
        for i,label in enumerate(LABELS):
            detail.append(dict(task=task,domain=domain,model=name,label=label,support=n[i],
                precision=p[i],recall=r[i],f1=f[i],**{f'pred_{k}':cm[i,j] for j,k in enumerate(LABELS)}))
    return pd.DataFrame(summary),pd.DataFrame(detail)


def paired(rows,winner,task):
    # Exactly one record per source review in each external task. Resample
    # the observed joint label/prediction combinations with multinomial counts.
    assert rows.review_id.is_unique
    encode=lambda col: pd.Categorical(rows[col],categories=LABELS).codes.astype(int)
    def macro(m):
        return (2*np.diagonal(m,axis1=-2,axis2=-1)/(m.sum(-1)+m.sum(-2))).mean(-1)
    results=[]
    for other in TRAINED+QWEN+(['VADER'] if task=='reviews' else []):
        if other==winner:
            continue
        cells=9*encode('label')+3*encode(winner)+encode(other)
        counts=np.bincount(cells,minlength=27)
        draws=np.random.default_rng(42).multinomial(len(rows),counts/len(rows),size=2000).reshape(-1,3,3,3)
        delta=macro(draws.sum(3))-macro(draws.sum(2))
        lo,hi=np.quantile(delta,[.025,.975])
        total=counts.reshape(3,3,3)
        results.append(dict(task=task,selected=winner,comparison=other,
            delta=macro(total.sum(2))-macro(total.sum(1)),lower=lo,upper=hi))
    return pd.DataFrame(results)


def choose(val):
    # Validation macro F1 alone determines the frozen checkpoint choices.
    assert set(val.domain)=={'validation'}
    def best(names):
        return val[val.model.isin(names)].sort_values('macro_f1',ascending=False).iloc[0].model
    return dict(primary=best(TRAINED),cpu_fallback=best(CLASSIC))


def evaluate():
    REPORT.mkdir(exist_ok=True,parents=True)
    near=pd.read_csv(OUT/'similar_reviews.csv').review_id
    selections={}
    summaries,details,intervals,slices=[],[],[],[]
    for task in TASKS:
        for domain in DOMAINS:
            rows=matched(task,domain)
            stats,detail=measures(task,domain,rows)
            summaries.append(stats)
            details.append(detail)
            if domain=='validation':
                selections[task]=choose(stats)
            else:
                rows.to_csv(OUT/task/f'{domain}_matched.csv',index=False)
            if domain=='Singapore':
                clean = rows[~rows.review_id.isin(near)]
                strict, strict_detail = measures(task,'Singapore strict',clean)
                summaries.append(strict)
                details.append(strict_detail)
                intervals.append(paired(clean,selections[task]['primary'],task))
                for name in TRANS:
                    cut=pd.read_csv(OUT/task/f'{name}.csv').truncated
                    for truncated in [False,True]:
                        subset=rows[cut.eq(truncated) & ~rows.review_id.isin(near)]
                        if len(subset):
                            slices.append(dict(task=task,model=name,truncated=truncated,n=len(subset),
                                accuracy=subset.label.eq(subset[name]).mean()))
    metrics=pd.concat(summaries,ignore_index=True)
    old=pd.read_csv(ROOT/'reports/bert/metrics.csv')
    old=pd.concat([old,pd.read_csv(ROOT/'reports/transformers/metrics.csv'),
                   pd.read_csv(ROOT/'reports/llm/metrics.csv').assign(split='test')],ignore_index=True)
    check=old.merge(metrics,left_on=['task','split','model'],right_on=['task','domain','model'],
                    suffixes=('_old',''),validate='m:1')
    assert len(check)==len(old)
    for k in ['accuracy','macro_f1','neutral_f1']:
        assert np.allclose(check[k],check[k+'_old'])
    results=dict(metrics=metrics,class_metrics=pd.concat(details,ignore_index=True),
                 intervals=pd.concat(intervals,ignore_index=True),length_slices=pd.DataFrame(slices))
    for key,table in results.items():
        table.to_csv(REPORT/f'{key}.csv',index=False)
    (REPORT/'selection.json').write_text(json.dumps(selections,indent=2))
    return results,selections


if __name__=='__main__':
    results,selections=evaluate()
    print(selections)
    print(results['metrics'].query("domain=='Singapore'").round(4).to_string(index=False))
