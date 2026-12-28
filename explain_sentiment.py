"""Word-level SHAP and Integrated Gradients for local sentiment checkpoints."""
import sys, json, re, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.bert_deps'))
import numpy as np
import joblib

LABELS = ['negative','neutral','positive']
CLASSIC = ['Logistic regression','Linear SVM','Multinomial NB','Random forest']
ENCODERS = ['BERT','DistilBERT','DeBERTa-v3']
ART = ROOT/'artifacts'
DEMO = [
    dict(task='reviews',text='The crew were kind but the seats were painfully uncomfortable.'),
    dict(task='sentences',text='The cabin crew were not helpful.'),
    dict(task='sentences',text='The cabin crew were helpful.'),
    dict(task='sentences',text='The flight departed at noon.'),
]


def spans(text):
    return [(m.start(),m.end()) for m in re.finditer(r'\S+',text)]


def record(name,method,units,pred,target,score,baseline,values,**extra):
    error = float(score-baseline-sum(values))
    if not np.all(np.isfinite([score,baseline,error,*values])):
        raise ValueError('Non-finite attribution')
    return dict(model=name,method=method,units=units,prediction=LABELS[int(pred)],
                target=LABELS[int(target)],score=float(score),baseline=float(baseline),
                values=list(map(float,values)),residual=error,**extra)


def classic_explanations(task,text,target=None):
    import shap
    vec = joblib.load(ART/'preprocessing'/task/'tfidf.joblib')
    models = [joblib.load(ART/'traditional_ml'/task/(name.lower().replace(' ','_')+'.joblib'))
              for name in CLASSIC]
    bounds = spans(text)
    n = len(bounds)
    words = [text[a:b] for a,b in bounds]
    full = vec.transform([text])
    preds = [int(model.predict(full)[0]) for model in models]
    targets = preds if target is None else [LABELS.index(target)]*len(models)
    def outputs(X):
        result=[]
        for model,name,k in zip(models,CLASSIC,targets):
            assert list(model.classes_) == [0,1,2]
            scores = model.decision_function(X) if name=='Linear SVM' else model.predict_proba(X)
            result.append(scores[:,k])
        return np.column_stack(result)
    def masked(masks):
        docs = [' '.join(word for word,on in zip(words,row) if on) for row in masks]
        return outputs(vec.transform(docs))
    # One binary feature per occurrence. Recompute n-grams and L2 normalization.
    exact = n<=10
    algorithm = 'exact' if exact else 'permutation'
    explainer = shap.Explainer(masked,np.zeros((1,n)),algorithm=algorithm,seed=42)
    budget = 2**n if exact else (2*n+1)*max(4,min(32,2048//n))
    exp = explainer(np.ones((1,n)),max_evals=budget,batch_size=256,silent=True)
    original = outputs(full)[0]
    base = outputs(vec.transform(['']))[0]
    np.testing.assert_allclose(exp.base_values[0],base,atol=1e-6)
    results = []
    for i,name in enumerate(CLASSIC):
        row = record(name,'SHAP','margin' if name=='Linear SVM' else 'probability',
                     preds[i],targets[i],original[i],base[i],exp.values[0,:,i],algorithm=algorithm)
        assert abs(row['residual']) < 1e-5
        results.append(row)
    return results


def pieces(name,task,text):
    from tokenizers import Tokenizer
    from transformer_comparison import source, tokenize, LIMIT
    limit = LIMIT[task]
    if name=='DeBERTa-v3':
        import sentencepiece as sp
        tok = sp.SentencePieceProcessor(model_file=str(source(name)/'spm.model'))
        proto = tok.encode_as_immutable_proto(text)
        body = list(proto.pieces)
        ids = [1]+[p.id for p in body[:limit-2]]+[2]
        offsets = [(p.begin,p.end) for p in body[:limit-2]]
        mask_id = len(tok)  # [MASK] is appended after the SentencePiece vocabulary
        truncated = len(body)>limit-2
    else:
        path = ART/'preprocessing' if name=='BERT' else source(name)
        tok = Tokenizer.from_file(str(path/'tokenizer.json'))
        enc = tok.encode(text)
        truncated = len(enc.ids)>limit
        tok.enable_truncation(max_length=limit)
        enc = tok.encode(text)
        ids,offsets = enc.ids,enc.offsets[1:-1]
        mask_id = tok.token_to_id('[MASK]')
    if name!='BERT':
        assert ids==tokenize(name,[text],limit)[0][0]
    assert len(offsets)==len(ids)-2 and offsets
    return ids,offsets,mask_id,truncated


def merge_words(text,offsets,weights):
    bounds = spans(text)
    summed = np.zeros(len(bounds))
    hits = np.zeros(len(bounds),dtype=int)
    for (a,b),value in zip(offsets,weights,strict=True):
        overlaps = np.array([max(0,min(b,end)-max(a,start)) for start,end in bounds])
        if not overlaps.any():
            # SentencePiece may emit a separate space. Attach it to the next word.
            overlaps[next((i for i,(start,_) in enumerate(bounds) if start>=b),len(bounds)-1)] = 1
        summed += float(value)*overlaps/overlaps.sum()
        hits += overlaps>0
    return summed,hits


def integrated(model,name,task,text,target=None):
    import torch
    from captum.attr import IntegratedGradients
    ids,offsets,mask_id,truncated = pieces(name,task,text)
    device = next(model.parameters()).device
    inputs = torch.tensor([ids],device=device)
    ref = inputs.clone()
    ref[:,1:-1] = mask_id
    embed = model.get_input_embeddings()
    x,base = embed(inputs).detach(),embed(ref).detach()
    def forward(z):
        mask = torch.ones(z.shape[:2],device=device,dtype=torch.long)
        return model(inputs_embeds=z,attention_mask=mask).logits
    with torch.no_grad():
        original = model(input_ids=inputs,attention_mask=torch.ones_like(inputs)).logits
        torch.testing.assert_close(original,forward(x),atol=1e-4,rtol=1e-4)
        pred = original.argmax(1).item()
        k = pred if target is None else LABELS.index(target)
        score,zero = original[0,k].item(),forward(base)[0,k].item()
    ig = IntegratedGradients(forward)
    for steps in [32,64,128,256]:
        attr = ig.attribute(x,baselines=base,target=k,n_steps=steps,method='gausslegendre',
                            internal_batch_size=min(16,max(1,512//len(ids))))
        values,hits = merge_words(text,offsets,attr[0,1:-1].sum(-1).detach().cpu().numpy())
        row = record(name,'Integrated Gradients','logit',pred,k,score,zero,values,
                     steps=steps,truncated=truncated,pieces=hits.tolist())
        if abs(row['residual']) <= .005+.005*abs(score-zero):
            break
    row['converged'] = abs(row['residual']) <= .005+.005*abs(score-zero)
    return row


def main(cases, family):
    for case in cases:
        text = case['text'].strip()
        if not text or case['task'] not in ['reviews','sentences']:
            raise ValueError('Supply nonempty text and a valid task.')
        case['text']=text
        case['words']=text.split()
        case['results']=[]
    if family=='classic':
        for case in cases:
            case['results']=classic_explanations(case['task'],case['text'],case.get('target'))
    else:
        import torch
        from bert_finetuning import restore as bert
        from transformer_comparison import restore
        from transformers.utils import logging
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        for task in dict.fromkeys(c['task'] for c in cases):
            for name in ENCODERS:
                model = (bert(task) if name=='BERT' else restore(name,task)).eval().requires_grad_(False)
                for c in cases:
                    if c['task']==task:
                        c['results'].append(integrated(model,name,task,c['text'],c.get('target')))
                del model
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    return cases


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family',choices=['classic','encoders'])
    parser.add_argument('--demo',action='store_true')
    args=parser.parse_args()
    print(json.dumps(main(DEMO if args.demo else json.load(sys.stdin),args.family)))
