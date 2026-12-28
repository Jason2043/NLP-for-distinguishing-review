"""Notebook helpers for signed word attributions. Keep model runtimes isolated."""
import json, subprocess, sys, html
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from IPython.display import HTML, display

ROOT = Path(__file__).resolve().parent
REPORT = ROOT/'reports/explainability'
COLOR = LinearSegmentedColormap.from_list('influence',['#ba4623','#f4f6f6','#006d68'])


def explain(cases):
    outputs = []
    for family in ['classic','encoders']:
        run = subprocess.run([sys.executable,str(ROOT/'explain_sentiment.py'),family],
                             input=json.dumps(cases),text=True,capture_output=True,cwd=ROOT)
        if run.returncode:
            raise RuntimeError(run.stderr)
        outputs.append(json.loads(run.stdout))
    result = []
    for a,b in zip(*outputs,strict=True):
        assert a['words']==b['words'] and a['task']==b['task']
        a['results'].extend(b['results'])
        for r in a['results']:
            assert len(r['values'])==len(a['words'])
        result.append(a)
    return result


def diagnostics(cases):
    data = []
    for i,c in enumerate(cases):
        for r in c['results']:
            total = sum(r['values'])
            data.append(dict(example=i+1,task=c['task'],model=r['model'],prediction=r['prediction'],
                explained=r['target'],units=r['units'],baseline=r['baseline'],contribution=total,
                score=r['score'],residual=r['residual'],algorithm=r.get('algorithm','IG'),
                steps=r.get('steps',0),passed=r.get('converged',abs(r['residual'])<1e-5),
                truncated=r.get('truncated',False)))
    return pd.DataFrame(data)


def export(cases):
    REPORT.mkdir(exist_ok=True,parents=True)
    diagnostics(cases).to_csv(REPORT/'checks.csv',index=False)
    rows = []
    for i,c in enumerate(cases):
        for r in c['results']:
            for j,(word,value) in enumerate(zip(c['words'],r['values'])):
                rows.append(dict(example=i+1,task=c['task'],model=r['model'],method=r['method'],
                                 prediction=r['prediction'],explained=r['target'],units=r['units'],
                                 position=j+1,word=word,contribution=value))
    pd.DataFrame(rows).to_csv(REPORT/'word_scores.csv',index=False)


def normalized(r):
    x=np.array(r['values'])
    return x/max(abs(x).max(),1e-10)


def highlight(c):
    parts=['<div style="font:15px/1.85 sans-serif">']
    for r in c['results']:
        title = f"{r['model']} · {r['prediction']} prediction · explaining {r['target']}"
        if not r.get('converged',True):
            title+=' · check numerical residual'
        if r.get('truncated'):
            title+=' · truncated input'
        parts.append(f'<div style="margin:12px 0 3px"><b>{title}</b></div>')
        for j,(w,v) in enumerate(zip(c['words'],normalized(r))):
            rgba = COLOR((v+1)/2)
            bg = '#%02x%02x%02x'%tuple(round(n*255) for n in rgba[:3])
            fg = 'white' if abs(v)>.62 else '#172735'
            tip=f"{r['values'][j]:+.5f} {r['units']}"
            if 'pieces' in r and r['pieces'][j]==0:
                bg,fg,tip='#ededed','#787878','Outside token window or no token'
            parts.append(f'<span title="{tip}" style="background:{bg};color:{fg};padding:3px;border-radius:4px">{html.escape(w)}</span> ')
    display(HTML(''.join(parts)+'</div>'))


def plot(c,filename,title):
    rows=c['results']
    data=np.stack([normalized(r) for r in rows])
    fig,ax=plt.subplots(figsize=(12,5.4))
    fig.subplots_adjust(top=.74,left=.205,right=.98,bottom=.16)
    fig.text(.02,.94,title,fontsize=17,weight='bold',color='#183451')
    fig.text(.02,.88,'Teal supports the predicted class. Rust opposes it. Color strength is relative within each row.',fontsize=11,color='#425861')
    ax.imshow(data,cmap=COLOR,vmin=-1,vmax=1,aspect='auto')
    ax.set_xticks(range(len(c['words'])),c['words'],fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)),[r['model']+'   ·   '+r['target'] for r in rows],fontsize=10)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
    for i in range(len(rows)):
        for j,v in enumerate(rows[i]['values']):
            ax.text(j,i,f'{v:+.2f}' if abs(v)>=.005 else '·',ha='center',va='center',
                    color='white' if abs(data[i,j])>.62 else '#192f40',fontsize=9)
    ax.axhline(3.5,color='white',lw=5)
    fig.text(.02,.065,'Top four rows: SHAP in probability units or SVM margin. Bottom three: Integrated Gradients in logit units.',fontsize=10,color='#425861')
    fig.text(.02,.025,'A dot marks a contribution smaller than 0.005 in magnitude. Compare words within a row.',fontsize=10,color='#425861')
    fig.savefig(REPORT/filename,dpi=160,bbox_inches='tight')
    plt.show()
