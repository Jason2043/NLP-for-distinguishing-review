"""Validate all six prediction sets and calculate paired intervals by review."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parent
REPORT = ROOT/'reports/transformers'
MODELS = ['BERT','DistilBERT','DeBERTa-v3']
TASKS = ['reviews','sentences']
LABELS = ['negative','neutral','positive']


def paired(counts):
    # Each review contributes one confusion matrix per model, including all its sentences.
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(2000):
        cm = counts[rng.integers(len(counts),size=len(counts))].sum(axis=0)
        f1 = (2*np.diagonal(cm,axis1=1,axis2=2)/(cm.sum(axis=1)+cm.sum(axis=2))).mean(axis=1)
        diffs.append(f1[1:]-f1[0])
    return np.quantile(diffs,[.025,.975],axis=0).T


def compare():
    summary, classes, intervals, histories = [], [], [], []
    for task in TASKS:
        for part in ['validation','test']:
            rows = pd.read_csv(ROOT/f'data/splits/{task}_{part}.csv',keep_default_na=False)
            ids = ['review_id','label'] + (['sentence_id'] if task=='sentences' else [])
            group, unique = pd.factorize(rows.review_id)
            counts = np.zeros((len(unique),len(MODELS),3,3),int)
            values = []
            for i,name in enumerate(MODELS):
                folder = ROOT/'artifacts'/('bert' if i==0 else f'transformers/{name}')/task
                data = pd.read_csv(folder/f'{part}.csv')
                assert data[ids].equals(rows[ids]) and data.prediction.isin(LABELS).all()
                path = ROOT/f'reports/bert/{task}_history.csv' if i==0 else REPORT/f'{name}_{task}_history.csv'
                history = pd.read_csv(path)
                meta = json.loads((folder/'config.json').read_text())
                assert history.loc[history.macro_f1.idxmax(),'epoch']==meta['epoch']
                p,r,f,n = precision_recall_fscore_support(data.label,data.prediction,labels=LABELS,zero_division=0)
                cm = confusion_matrix(data.label,data.prediction,labels=LABELS)
                if part=='validation':
                    assert np.isclose(f.mean(),meta['validation_macro_f1'],atol=.0001)
                    histories.append(history.assign(model=name,task=task))
                for j,label in enumerate(LABELS):
                    classes.append(dict(task=task,split=part,model=name,label=label,
                        precision=p[j],recall=r[j],f1=f[j],support=n[j],
                        **{'pred_'+k:cm[j,h] for h,k in enumerate(LABELS)}))
                summary.append(dict(task=task,split=part,model=name,epoch=meta['epoch'],
                    rows=len(rows),accuracy=cm.trace()/cm.sum(),macro_f1=f.mean(),
                    neutral_f1=f[1],neutral_recall=r[1],weighted_f1=np.average(f,weights=n),
                    fit_seconds=history.seconds.iloc[-1]))
                values.append(f.mean())
                np.add.at(counts,(group,i,rows.label_id,pd.Categorical(data.prediction,categories=LABELS).codes),1)
            if part=='test':
                for i,(lo,hi) in enumerate(paired(counts),1):
                    intervals.append(dict(task=task,model=MODELS[i],delta=values[i]-values[0],lower=lo,upper=hi))
    output = {'metrics':pd.DataFrame(summary),'class_metrics':pd.DataFrame(classes),
              'intervals':pd.DataFrame(intervals),'history':pd.concat(histories,ignore_index=True)}
    for key,df in output.items():
        df.to_csv(REPORT/f'{key}.csv',index=False)
    return output


if __name__=='__main__':
    for k,d in compare().items():
        if k in ['metrics','intervals']:
            print(d.round(4).to_string(index=False))
