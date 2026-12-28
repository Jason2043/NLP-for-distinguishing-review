"""Recompute paired sentiment metrics on the exact rows used by notebook 06."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from llm_classification import ROOT, SPLITS, SAVE, REV, LABELS, DEMOS, prompt

REPORT = ROOT/'reports/llm'
NAMES = ['DistilBERT','DeBERTa-v3','Qwen zero-shot','Qwen three-shot']
REFERENCE = {'reviews':'DeBERTa-v3','sentences':'DistilBERT'}


def matched(task):
    path = SPLITS/f'{task}_test.csv'
    test = pd.read_csv(path,keep_default_na=False)
    ids = ['review_id','label'] + (['sentence_id'] if task=='sentences' else [])
    rows = test[ids].copy()
    assert rows[ids[-1] if task=='sentences' else 'review_id'].is_unique
    manifest = pd.read_csv(SPLITS/'review_manifest.csv').set_index('review_id')
    assert manifest.loc[rows.review_id,'split'].eq('test').all()
    train = pd.read_csv(SPLITS/f'{task}_train.csv',keep_default_na=False)
    assert not rows.review_id.isin(train.review_id).any()
    assert not test.text.str.casefold().isin(train.text.str.casefold()).any()
    for name in NAMES:
        if name.startswith('Qwen'):
            mode = 'zero' if name==NAMES[2] else 'few'
            pred = pd.read_csv(SAVE/task/f'{mode}.csv')
            meta = json.loads((SAVE/task/f'{mode}.json').read_text())
            assert meta['signature']==hashlib.sha256(path.read_bytes()+(prompt(task,mode)+REV).encode()).hexdigest()
            logits = pred[['logit_'+label for label in LABELS]].to_numpy()
            assert np.isfinite(logits).all()
            assert np.array_equal(np.array(LABELS)[logits.argmax(1)],pred.prediction)
        else:
            pred = pd.read_csv(ROOT/'artifacts/transformers'/name/task/'test.csv')
        assert pred[ids].equals(rows[ids]) and pred.prediction.isin(LABELS).all()
        rows[name] = pred.prediction
    return rows


def compare():
    REPORT.mkdir(exist_ok=True,parents=True)
    summary,classes,intervals,switches = [],[],[],[]
    prior = pd.read_csv(ROOT/'reports/transformers/metrics.csv')
    for task in DEMOS:
        rows = matched(task)
        group, unique = pd.factorize(rows.review_id)
        matrices = np.zeros((len(unique),4,3,3),dtype=int)
        encode = lambda s: pd.Categorical(s,categories=LABELS).codes
        scores = {}
        for i,name in enumerate(NAMES):
            y,pred = rows.label,rows[name]
            p,r,f,n = precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
            cm = confusion_matrix(y,pred,labels=LABELS)
            np.add.at(matrices,(group,i,encode(y),encode(pred)),1)
            scores[name] = f.mean()
            if i<2:
                old = prior.query("task==@task and model==@name and split=='test'").iloc[0]
                assert np.isclose(old.macro_f1,f.mean()) and np.isclose(old.accuracy,(pred==y).mean())
            summary.append(dict(task=task,model=name,rows=len(rows),accuracy=(pred==y).mean(),
                macro_f1=f.mean(),weighted_f1=np.average(f,weights=n),neutral_f1=f[1],
                neutral_precision=p[1],neutral_recall=r[1],neutral_predictions=cm[:,1].sum()))
            for j,lab in enumerate(LABELS):
                classes.append(dict(task=task,model=name,label=lab,precision=p[j],recall=r[j],f1=f[j],
                    support=n[j],**{'pred_'+k:cm[j,h] for h,k in enumerate(LABELS)}))
        zero, few = rows[NAMES[2]],rows[NAMES[3]]
        correct = rows.label
        switches.append(dict(task=task,changed=int((zero!=few).sum()),
            corrected=int(((few==correct)&(zero!=correct)).sum()),
            introduced=int(((few!=correct)&(zero==correct)).sum()),
            changed_still_wrong=int(((few!=zero)&(few!=correct)&(zero!=correct)).sum())))
        rows.to_csv(SAVE/task/'matched.csv',index=False)
        rng = np.random.default_rng(42)
        sample_scores = []
        for _ in range(2000):
            cm = matrices[rng.integers(len(unique),size=len(unique))].sum(axis=0)
            sample_scores.append((2*np.diagonal(cm,axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))).mean(1))
        boot = np.array(sample_scores)
        for model,base in [(NAMES[3],NAMES[2]),(NAMES[2],REFERENCE[task]),(NAMES[3],REFERENCE[task])]:
            lo,hi = np.quantile(boot[:,NAMES.index(model)]-boot[:,NAMES.index(base)],[.025,.975])
            intervals.append(dict(task=task,model=model,baseline=base,delta=scores[model]-scores[base],lower=lo,upper=hi))
    results = dict(metrics=summary,class_metrics=classes,intervals=intervals,changes=switches)
    for key,records in results.items():
        results[key] = pd.DataFrame(records)
        results[key].to_csv(REPORT/f'{key}.csv',index=False)
    return results


if __name__=='__main__':
    for key,table in compare().items():
        if key!='class_metrics':
            print(table.round(4).to_string(index=False))
