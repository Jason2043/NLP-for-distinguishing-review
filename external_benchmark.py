"""Run frozen models on the original Singapore Airlines reviews without refitting."""
from pathlib import Path
import sys, json, time, subprocess, os
if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd
import numpy as np
ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
LABELS = ['negative','neutral','positive']
from llm_classification import prompt,REV,MODES

ART = ROOT/'artifacts'
OUT = ART/'external'
REPORT = ROOT/'reports/final_evaluation'
TASKS = ['reviews','sentences']
CLASSIC = ['Multinomial NB','Logistic regression','Linear SVM','Random forest']
TRANS = ['BERT','DistilBERT','DeBERTa-v3']
QWEN = ['Qwen zero-shot','Qwen three-shot']


def prepare():
    from preprocess import key
    import nltk
    from nltk.tokenize import PunktTokenizer
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    nltk.data.path.insert(0,str(DATA/'nltk_data'))
    tok = PunktTokenizer('english')
    tok._params.abbrev_types.update(['mr','mrs','dr','ms','e.g','i.e','etc','vs'])
    vader = SentimentIntensityAnalyzer()
    from sentiment_labels import polarity
    for task in TASKS:
        (OUT/task).mkdir(exist_ok=True,parents=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    raw = pd.read_csv(DATA/'raw/singapore_airlines_reviews.csv',usecols=['text','rating'])
    assert raw.rating.isin([1,2,3,4,5]).all() and raw.text.notna().all()
    raw['review_id'] = 'SQ-'+(raw.index+1).astype(str)
    raw['text'] = raw.text.str.split().str.join(' ')
    raw['label'] = raw.rating.map({1:'negative',2:'negative',3:'neutral',4:'positive',5:'positive'})
    previous = pd.read_csv(DATA/'processed/airlines_clean.csv',usecols=['text'])
    seen = key(raw.text).isin(key(previous.text))
    dup = key(raw.text).duplicated()
    reviews = raw[~(seen|dup)][['review_id','text','label','rating']]
    reviews.to_csv(OUT/'reviews/inputs.csv',index=False)
    source = pd.read_csv(DATA/'processed/sentences_labeled.csv',usecols=['sentence'],keep_default_na=False)
    banned = set(key(source.sentence))
    rng = np.random.default_rng(42)
    rows = []
    for rid,text in reviews[['review_id','text']].itertuples(index=False):
        eligible = [(i,s) for i,s in enumerate(tok.tokenize(text),1)
                    if len(s.split())>=4 and s.casefold() not in banned]
        if eligible:
            i,s = eligible[rng.integers(len(eligible))]
            rows.append((rid,f'{rid}-{i}',s,polarity(vader.polarity_scores(s)['compound'])))
    sentences = pd.DataFrame(rows,columns=['review_id','sentence_id','text','label'])
    sentences.to_csv(OUT/'sentences/inputs.csv',index=False)
    audit = dict(raw=len(raw),exact_overlaps=int(seen.sum()),duplicates=int(dup.sum()),
                 reviews=len(reviews),sentences=len(sentences),seed=42)
    (REPORT/'coverage.json').write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)


def llm():
    from llm_classification import get_folder,run,Tokenizer
    from mlx_lm.utils import load_model
    import mlx.core as mx
    folder=get_folder()
    model,_=load_model(folder)
    model.eval()
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    mx.set_cache_limit(1024**3)
    for task in TASKS:
        for mode in MODES:
            run(model,tok,task,mode,input_path=OUT/task/'inputs.csv',output_dir=OUT/task)


def inputs(task):
    return pd.read_csv(OUT/task/'inputs.csv',keep_default_na=False)


def result_frame(df):
    return df[[k for k in ['review_id','sentence_id','label'] if k in df]].copy()


def classic():
    import joblib
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    from sentiment_labels import polarity
    nltk.data.path.insert(0,str(DATA/'nltk_data'))
    vader = SentimentIntensityAnalyzer()
    for task in TASKS:
        df = inputs(task)
        out = result_frame(df)
        if task=='reviews':
            out['VADER'] = [polarity(vader.polarity_scores(t)['compound']) for t in df.text]
        vec = joblib.load(ART/'preprocessing'/task/'tfidf.joblib')
        x = vec.transform(df.text)
        for name in CLASSIC:
            model = joblib.load(ART/'traditional_ml'/task/(name.lower().replace(' ','_')+'.joblib'))
            assert list(model.classes_)==[0,1,2]
            out[name] = np.array(list(LABELS))[model.predict(x)]
        out.to_csv(OUT/task/'classic.csv',index=False)


def encoder(name,task):
    import torch
    from tokenizers import Tokenizer
    from bert_finetuning import restore,DEVICE
    from transformer_comparison import restore as load_other, tokenize, LIMIT
    if name=='BERT':
        model = restore(task)
        tok = Tokenizer.from_file(str(ART/'preprocessing/tokenizer.json'))
        def encode(texts):
            full = [x.ids for x in tok.encode_batch(texts)]
            return [s[:-1][:LIMIT[task]-1]+[s[-1]] for s in full],np.array(list(map(len,full)))
    else:
        model = load_other(name,task)
        def encode(texts):
            return tokenize(name,texts,LIMIT[task])
    @torch.inference_mode()
    def infer(texts):
        seqs,lengths = encode(texts)
        order=np.argsort(np.minimum(lengths,LIMIT[task]),kind='stable')
        preds=np.empty(len(texts),dtype=int)
        batch=32 if task=='reviews' else 96
        for start in range(0,len(order),batch):
            idx=order[start:start+batch]
            width=max(len(seqs[i]) for i in idx)
            width=min(LIMIT[task],(width+15)//16*16)
            padded=np.zeros((len(idx),width),dtype=np.int64)
            for j,i in enumerate(idx):
                padded[j,:len(seqs[i])]=seqs[i]
            ids=torch.from_numpy(padded).to(DEVICE)
            logits=model(input_ids=ids,attention_mask=ids.ne(0).long()).logits
            scores=logits.cpu().numpy()
            assert np.isfinite(scores).all()
            preds[idx]=scores.argmax(1)
        return np.array(list(LABELS))[preds],lengths>LIMIT[task]
    return infer


def encoders():
    import gc
    from bert_finetuning import DEVICE
    import torch
    for task in TASKS:
        df=inputs(task)
        for name in TRANS:
            start=time.perf_counter()
            predict=encoder(name,task)
            out=result_frame(df)
            out[name],out['truncated']=predict(df.text.tolist())
            out.to_csv(OUT/task/f'{name}.csv',index=False)
            print(name,task,'rows',len(out),'truncated',out.truncated.sum(),'seconds',round(time.perf_counter()-start,1),flush=True)
            del predict
            gc.collect()
            if DEVICE=='mps':
                torch.mps.empty_cache()


def aspects():
    import torch
    from aspect_sentiment import extract,score,load_model
    from aspect_reports import collapse,summarize
    rows=inputs('sentences').rename(columns={'text':'sentence'})
    hits=extract(rows)
    engine=load_model()
    # A long target must not be silently removed by truncation.
    lengths=np.array(list(map(len,engine[1].encode(hits.sentence.tolist()))))
    term=np.array(list(map(len,engine[1].encode(hits.target.tolist()))))
    valid=lengths+term+3<=engine[0].config.max_position_embeddings
    pred=score(hits[valid],engine)
    pred.to_csv(OUT/'aspects.csv',index=False)
    summarize(collapse(pred),['aspect']).to_csv(REPORT/'external_aspects.csv',index=False)
    (REPORT/'aspect_coverage.json').write_text(json.dumps(dict(sentences=len(rows),
        matched=int(pred.sentence_id.nunique()),mentions=len(pred),too_long=int((~valid).sum())),indent=2))


if __name__=='__main__':
    commands={'prepare':prepare,'classic':classic,'encoders':encoders,'llm':llm,'aspects':aspects}
    if sys.argv[1]=='all':
        for command in commands:
            subprocess.run([sys.executable,'-u',__file__,command],check=True)
    else:
        commands[sys.argv[1]]()
