"""Local interactive inference timing. Run after the batch benchmarks, not during them."""
import os
if __name__=='__main__':
    os.environ['OMP_NUM_THREADS']='1'
import sys, time, subprocess, gc
from external_benchmark import ART, OUT, REPORT, TASKS, CLASSIC, TRANS, QWEN, LABELS, inputs, MODES
from pathlib import Path
import numpy as np
import pandas as pd


def measure(fn,task,name,device):
    df=inputs(task)
    # Same independent set of 40 stratified-by-length positions for every model.
    order=np.argsort(df.text.str.len().to_numpy(),kind='stable')
    sample=df.iloc[order[((np.arange(40)+.5)*len(df)/40).astype(int)]]
    docs=sample.text.tolist()
    for text in docs[::8]:
        fn(text)
    timings,outputs=[],[]
    for text in docs:
        t=time.perf_counter()
        result=fn(text)
        timings.append(1000*(time.perf_counter()-t))
        outputs.append(result)
    assert set(outputs)<=set(LABELS)
    if name in CLASSIC:
        expected=pd.read_csv(OUT/task/'classic.csv')[name]
    elif name in TRANS:
        expected=pd.read_csv(OUT/task/f'{name}.csv')[name]
    else:
        expected=pd.read_csv(OUT/task/(MODES[QWEN.index(name)]+'.csv')).prediction
    row=dict(task=task,model=name,device=device,n=len(docs),median_ms=np.median(timings),
             p95_ms=np.percentile(timings,95),batch_matches=int((expected.iloc[sample.index].values==outputs).sum()))
    print(row,flush=True)
    return row


def traditional():
    import joblib
    for task in TASKS:
        vectorizer=joblib.load(ART/'preprocessing'/task/'tfidf.joblib')
        for name in CLASSIC:
            model=joblib.load(ART/'traditional_ml'/task/(name.lower().replace(' ','_')+'.joblib'))
            def predict(text):
                return LABELS[model.predict(vectorizer.transform([text]))[0]]
            yield measure(predict,task,name,'CPU')


def transformers():
    import torch
    from tokenizers import Tokenizer
    import sentencepiece as sp
    from bert_finetuning import DEVICE,restore
    from transformer_comparison import restore as other,source,LIMIT
    for task in TASKS:
        for name in TRANS:
            model=restore(task) if name=='BERT' else other(name,task)
            limit=LIMIT[task]
            if name=='DeBERTa-v3':
                tok=sp.SentencePieceProcessor(model_file=str(source(name)/'spm.model'))
                def encode(text):
                    return [1]+tok.encode(text)[:limit-2]+[2]
            else:
                path=ART/'preprocessing' if name=='BERT' else source(name)
                tok=Tokenizer.from_file(str(path/'tokenizer.json'))
                tok.enable_truncation(max_length=limit)
                def encode(text):
                    return tok.encode(text).ids
            @torch.inference_mode()
            def predict(text):
                ids=encode(text)
                padded=ids+[0]*(-len(ids)%16)
                x=torch.tensor([padded],device=DEVICE)
                return LABELS[model(input_ids=x,attention_mask=x.ne(0).long()).logits.argmax(-1).item()]
            yield measure(predict,task,name,DEVICE)
            del model
            gc.collect()
            if DEVICE=='mps':
                torch.mps.empty_cache()


def qwen():
    from llm_classification import get_folder,Tokenizer,prompt
    from mlx_lm.utils import load_model
    import mlx.core as mx
    folder=get_folder()
    model,_=load_model(folder)
    model.eval()
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    ids=mx.array([tok.encode(label).ids[0] for label in LABELS])
    for task in TASKS:
        for name,mode in zip(QWEN,MODES):
            prefix=prompt(task,mode)
            def predict(text):
                query=prefix+'<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'
                x=mx.array([tok.encode(query,add_special_tokens=False).ids])
                last=model.model(x)[:,-1,:]
                logits=model.model.embed_tokens.as_linear(last)[:,ids]
                return LABELS[int(mx.argmax(logits).item())]
            yield measure(predict,task,name,'MLX')


if __name__=='__main__':
    jobs={'classic':traditional,'encoders':transformers,'qwen':qwen}
    if len(sys.argv)>1:
        job=sys.argv[1]
        pd.DataFrame(list(jobs[job]())).to_csv(OUT/f'timing_{job}.csv',index=False)
    else:
        for job in jobs:
            subprocess.run([sys.executable,__file__,job],check=True)
        pd.concat([pd.read_csv(OUT/f'timing_{job}.csv') for job in jobs]).to_csv(REPORT/'latency.csv',index=False)
