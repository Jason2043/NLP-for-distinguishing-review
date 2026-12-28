"""Train fixed baselines, select by validation macro F1 and score frozen models."""
from pathlib import Path
from time import perf_counter
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / 'data/splits'
FEATURES = ROOT / 'artifacts/preprocessing'
MODELS = ROOT / 'artifacts/traditional_ml'
REPORT = ROOT / 'reports/traditional_ml'
TASKS = ['reviews', 'sentences']
LABELS = ['negative', 'neutral', 'positive']
IDS = [0, 1, 2]


def candidates():
    return {
        'Multinomial NB': MultinomialNB(alpha=0.1),
        'Logistic regression': LogisticRegression(C=4, class_weight='balanced', max_iter=1000),
        'Linear SVM': LinearSVC(C=1, class_weight='balanced', random_state=42, max_iter=5000),
        'Random forest': RandomForestClassifier(n_estimators=100, max_depth=80,
            max_features='sqrt', class_weight='balanced_subsample', random_state=42, n_jobs=4)
    }


def load(task, part):
    rows = pd.read_csv(SPLITS/f'{task}_{part}.csv',keep_default_na=False)
    x = load_npz(FEATURES/task/f'{part}_tfidf.npz').tocsr()
    y = rows.label_id.to_numpy()
    assert x.shape[0] == len(rows) and np.all(x.data >= 0)
    assert set(y) == set(IDS) and np.array_equal(np.array(LABELS)[y],rows.label)
    manifest = pd.read_csv(SPLITS/'review_manifest.csv').set_index('review_id')
    assert manifest.loc[rows.review_id,'split'].eq(part).all()
    if task == 'sentences':
        audit = pd.read_csv(SPLITS/'sentence_manifest.csv')
        expected = audit[audit.split.eq(part) & audit.status.eq('use')]
        assert np.array_equal(expected.sentence_id, rows.sentence_id)
    else:
        assert np.array_equal(manifest.index[manifest.split.eq(part)],rows.review_id)
    return x, y, rows


def model_path(task, name):
    return MODELS/task/(name.lower().replace(' ','_')+'.joblib')


def evaluate(task, part, name, model, fit_seconds, data):
    x, y, rows = data
    pred = model.predict(x)
    times = []
    for _ in range(3):
        start = perf_counter()
        model.predict(x)
        times.append(perf_counter()-start)
    p, r, f, n = precision_recall_fscore_support(y,pred,labels=IDS,zero_division=0)
    cm = confusion_matrix(y, pred, labels=IDS)
    summary = dict(task=task, split=part, model=name, accuracy=accuracy_score(y,pred),
                   macro_f1=f.mean(), neutral_f1=f[1], weighted_f1=np.average(f,weights=n),
                   fit_seconds=fit_seconds, ms_per_1000=np.median(times)*1e6/len(y))
    detail = [dict(task=task, split=part, model=name, label=label, precision=p[i],
                   recall=r[i], f1=f[i], support=n[i],
                   **{f'pred_{v}':cm[i,j] for j,v in enumerate(LABELS)})
              for i,label in enumerate(LABELS)]
    result = rows[[c for c in ['review_id','sentence_id','label'] if c in rows]].copy()
    result['prediction'] = np.array(LABELS)[pred]
    result.to_csv(model_path(task,name).with_suffix(f'.{part}.csv'),index=False)
    return summary, detail


def run():
    REPORT.mkdir(exist_ok=True,parents=True)
    results, details, winners = [], [], {}
    with threadpool_limits(limits=1, user_api='blas'):
        for task in TASKS:
            (MODELS/task).mkdir(exist_ok=True,parents=True)
            x, y, _ = load(task,'train')
            val = load(task,'validation')
            scores = {}
            for name, model in candidates().items():
                start = perf_counter()
                model.fit(x,y)
                elapsed = perf_counter()-start
                joblib.dump(model,model_path(task,name),compress=2)
                row, per_class = evaluate(task,'validation',name,model,elapsed,val)
                results.append(row)
                details.extend(per_class)
                scores[name] = row['macro_f1']
                print(f"{task:10} {name:20} validation macro F1 {scores[name]:.3f}",flush=True)
            winners[task] = max(scores,key=scores.get)
        (MODELS/'selected.json').write_text(json.dumps(winners,indent=2))
        # No model selection, feature changes or retraining after this point.
        for task in TASKS:
            test = load(task,'test')
            for record in [r for r in results if r['task']==task and r['split']=='validation']:
                name = record['model']
                model = joblib.load(model_path(task,name))
                row, per_class = evaluate(task,'test',name,model,record['fit_seconds'],test)
                results.append(row)
                details.extend(per_class)
    scores = pd.DataFrame(results)
    scores['selected'] = scores.model.eq(scores.task.map(winners))
    by_class = pd.DataFrame(details)
    scores.to_csv(REPORT/'metrics.csv',index=False)
    by_class.to_csv(REPORT/'class_metrics.csv',index=False)
    return scores, by_class, winners


if __name__ == '__main__':
    print(run()[0].round(4).to_string(index=False))
