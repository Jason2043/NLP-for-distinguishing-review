"""Evaluate only explicit, independent three-class judgments from the live queue."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from holdout_predictions import QUEUE, DEST, ROOT, LABELS, IDS

REPORT = ROOT/'reports/human_validation'


def evaluate(queue=QUEUE, dest=DEST, report=REPORT):
    rows = pd.read_csv(queue,keep_default_na=False)
    status = rows.get('review_status',pd.Series('',index=rows.index))
    if not rows.human_label.isin(LABELS+['']).all() or not status.isin(['','mixed','skipped']).all():
        raise ValueError('Unexpected label or status. Check the annotation file.')
    judged = rows.human_label.isin(LABELS)
    assert not (judged & status.ne('')).any()
    inputs = pd.read_csv(dest/'inputs.csv',keep_default_na=False).rename(columns={'text':'sentence'})
    pred = pd.read_csv(dest/'predictions.csv',keep_default_na=False)
    assert rows.review_id.is_unique and rows.sentence_id.is_unique
    assert inputs[IDS+['sentence']].equals(rows[IDS+['sentence']]) and pred[IDS].equals(rows[IDS])
    models = pred.columns.drop(IDS)
    assert len(models)==10 and pred[models].isin(LABELS).all().all()
    report.mkdir(parents=True,exist_ok=True)
    counts = {k:int(rows.human_label.eq(k).sum()) for k in LABELS}
    progress = dict(total=len(rows),judged=int(judged.sum()),unseen=int((~judged & status.eq('')).sum()),
                    mixed=int(status.eq('mixed').sum()),skipped=int(status.eq('skipped').sum()),**counts)
    pd.DataFrame([progress]).to_csv(report/'progress.csv',index=False)
    y = rows.loc[judged,'human_label']
    overall,detail = [],[]
    for name in models:
        if not len(y):
            break
        chosen = pred.loc[judged,name]
        p,r,f,n = precision_recall_fscore_support(y,chosen,labels=LABELS,zero_division=0)
        cm = confusion_matrix(y,chosen,labels=LABELS)
        assert cm.sum()==len(y)
        overall.append(dict(model=name,judged=len(y),correct=int(cm.trace()),
            accuracy=cm.trace()/len(y),macro_f1=f.mean() if n.min()>0 else np.nan,
            weighted_f1=np.average(f,weights=n),neutral_f1=f[1] if n[1] else np.nan))
        for j,label in enumerate(LABELS):
            detail.append(dict(model=name,label=label,support=n[j],precision=p[j] if cm[:,j].sum() else np.nan,
                recall=r[j] if n[j] else np.nan,f1=f[j] if n[j] else np.nan,
                **{'pred_'+k:cm[j,h] for h,k in enumerate(LABELS)}))
    scores = pd.DataFrame(overall,columns=['model','judged','correct','accuracy','macro_f1','weighted_f1','neutral_f1'])
    classes = pd.DataFrame(detail,columns=['model','label','support','precision','recall','f1']+['pred_'+k for k in LABELS])
    scores.to_csv(report/'metrics.csv',index=False)
    classes.to_csv(report/'class_metrics.csv',index=False)
    return progress,scores,classes


if __name__=='__main__':
    progress,scores,_ = evaluate()
    print(progress)
    if len(scores):
        print(scores.sort_values('macro_f1',ascending=False).round(4).to_string(index=False))
