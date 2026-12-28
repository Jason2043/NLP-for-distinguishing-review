"""Notebook tables and charts for the frozen-model comparison."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from final_evaluation import REPORT, LABELS, TASKS, OUT, DATA, TRAINED, TRANS, QWEN, CLASSIC

NAVY, TEAL, ORANGE, GRAY = '#1b405a','#007669','#bf562c','#6e7f90'


def table_for(metrics,task):
    data = metrics[metrics.task.eq(task)]
    wide=data.pivot(index='model',columns='domain',values='macro_f1')
    external=data[data.domain.eq('Singapore strict')].set_index('model')
    table=wide[['validation','test','Singapore strict']].rename(columns={
        'validation':'validation_f1','test':'internal_f1','Singapore strict':'external_f1'})
    table['difference']=table.external_f1-table.internal_f1
    table=table.join(external[['accuracy','neutral_f1','neutral_recall','negative_recall']])
    return table.sort_values('external_f1',ascending=False)


def transfer_plot(metrics,selected):
    fig,axes=plt.subplots(1,2,figsize=(13,6.3),layout='constrained')
    for task,ax in zip(TASKS,axes):
        data=table_for(metrics,task)
        y=np.arange(len(data))
        ax.hlines(y,data.internal_f1,data.external_f1,color='#aec1c7',lw=2)
        ax.scatter(data.internal_f1,y,s=42,color='white',edgecolor=NAVY,lw=1.6,label='Multi-airline test',zorder=3)
        ax.scatter(data.external_f1,y,s=36,color=TEAL,label='Singapore Airlines',zorder=4)
        for i,(model,row) in enumerate(data.iterrows()):
            ax.text(1.00,i,f'{row.external_f1:.3f}',ha='right',va='center',color=TEAL,fontweight='bold' if model==selected[task]['primary'] else 'normal')
        ax.set_yticks(y,data.index)
        for label in ax.get_yticklabels():
            if label.get_text()==selected[task]['primary']:
                label.set_fontweight('bold')
        ax.set(xlim=(.17,1.01),ylim=(len(data)-.5,-.7),xticks=[.2,.4,.6,.8],xlabel='Macro F1')
        ax.grid(axis='x',alpha=.18)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1),frameon=False,fontsize=9)
        ax.set_title('Review ratings' if task=='reviews' else 'Sentence agreement with VADER',loc='left',pad=37,color=NAVY,fontweight='bold')
    fig.savefig(REPORT/'transfer.png',dpi=170,bbox_inches='tight')
    plt.show()


def confusion_plot(detail,selected):
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for task,ax in zip(TASKS,axes):
        name=selected[task]['primary']
        data=detail[(detail.task==task)&(detail.model==name)&(detail.domain=='Singapore strict')]
        cm=data.set_index('label').loc[LABELS,['pred_'+k for k in LABELS]].to_numpy()
        pct=cm/cm.sum(1,keepdims=True)
        ax.imshow(pct,cmap='Blues',vmin=0,vmax=1)
        for i,j in np.ndindex(cm.shape):
            ax.text(j,i,f'{pct[i,j]:.1%}\n({cm[i,j]:,})',ha='center',va='center',color='white' if pct[i,j]>.55 else NAVY)
        ax.set_yticks(range(3),LABELS)
        ax.set_xticks(range(3),LABELS)
        ax.set(title=f'{task.capitalize()} · {name}',xlabel='Prediction',ylabel='Rating band' if task=='reviews' else 'VADER label')
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.savefig(REPORT/'external_confusion.png',dpi=170,bbox_inches='tight')
    plt.show()


def review_breakdown(selected):
    name=selected['reviews']['primary']
    reviews=pd.read_csv(OUT/'reviews/Singapore_matched.csv')
    source=pd.read_csv(DATA/'raw/singapore_airlines_reviews.csv',usecols=['rating','published_date'])
    source['review_id']='SQ-'+(source.index+1).astype(str)
    source['year']=source.published_date.str[:4]
    df=reviews.merge(source,on='review_id',validate='1:1')
    df=df[~df.review_id.isin(pd.read_csv(OUT/'similar_reviews.csv').review_id)].copy()
    df['correct']=df[name].eq(df.label)
    df['negative_rating']=df.rating.le(2)
    df['positive_rating']=df.rating.ge(4)
    by_star=pd.crosstab(df.rating,df[name]).reindex(columns=LABELS,fill_value=0)
    by_star['reviews']=by_star.sum(axis=1)
    by_star['agreement']=df.groupby('rating').correct.mean()
    by_year=df.groupby('year').agg(reviews=('review_id','size'),positive_share=('positive_rating','mean'),
                                   negative_share=('negative_rating','mean'),agreement=('correct','mean'))
    by_star.to_csv(REPORT/'review_stars.csv')
    by_year.to_csv(REPORT/'review_years.csv')
    return by_star,by_year


def latency_plot(metrics,latency,selected):
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.9),layout='constrained')
    for task,ax in zip(TASKS,axes):
        chart=table_for(metrics,task).join(latency[latency.task==task].set_index('model')).dropna(subset=['median_ms'])
        for name,r in chart.iterrows():
            color=TEAL if name in TRANS else ORANGE if name in QWEN else NAVY
            ax.scatter(r.median_ms,r.external_f1,s=80 if name==selected[task]['primary'] else 37,color=color,zorder=3)
        ax.set_xscale('log')
        ax.set(xlabel='Warm median latency (ms, logarithmic)',ylabel='External macro F1')
        ax.set_title(task.capitalize(),loc='left',color=NAVY)
        ax.margins(x=.16,y=.18)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(alpha=.2)
        # Numbered markers keep overlapping models distinguishable in the accompanying table.
        for i,(name,row) in enumerate(chart.iterrows(),1):
            ax.annotate(str(i),(row.median_ms,row.external_f1),xytext=(4,5 if i%2 else -11),
                        textcoords='offset points',fontsize=9)
    fig.savefig(REPORT/'speed_accuracy.png',dpi=170,bbox_inches='tight')
    plt.show()
