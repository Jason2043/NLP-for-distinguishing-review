"""Partial fine-tuning with frozen prefix caching and matched BERT evaluation rows."""
from bert_finetuning import (ROOT, DEVICE, SPLITS, LABELS, TASKS, EPOCHS, load_data,
                             metrics, mask_for, get_linear_schedule_with_warmup)
from pathlib import Path
import argparse, gc, time, json
import torch
from torch import nn
import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
import sentencepiece as sp

SAVE = ROOT/'artifacts/transformers'
REPORT = ROOT/'reports/transformers'
SOURCES = {
    'DistilBERT': ('distilbert/distilbert-base-uncased','12040accade4e8a0f71eabdb258fecc2e7e948be'),
    'DeBERTa-v3': ('microsoft/deberta-v3-base','8ccc9b6f36199bec6961081d44eb72fb3f7353f3')
}
LIMIT = {'reviews':448,'sentences':64}


def source(name):
    repo, rev = SOURCES[name]
    files = ['config.json'] + (['spm.model','pytorch_model.bin'] if name=='DeBERTa-v3'
                               else ['tokenizer.json','model.safetensors'])
    folder = Path.home()/'.cache/huggingface/hub'/('models--'+repo.replace('/','--'))/'snapshots'/rev
    if not all((folder/f).exists() for f in files):
        folder = Path(snapshot_download(repo,revision=rev,allow_patterns=files))
    return folder


def tokenize(name, texts, limit):
    if name == 'DistilBERT':
        tok = Tokenizer.from_file(str(source(name)/'tokenizer.json'))
        seqs = [e.ids for e in tok.encode_batch(texts)]
    else:
        tok = sp.SentencePieceProcessor(model_file=str(source(name)/'spm.model'))
        assert [tok.id_to_piece(i) for i in range(3)] == ['[PAD]','[CLS]','[SEP]']
        seqs = [[1]+ids+[2] for ids in tok.encode(texts,num_threads=4)]
    lengths = np.array(list(map(len,seqs)))
    return [x[:-1][:limit-1]+x[-1:] for x in seqs], lengths


def initialize(name):
    model, info = AutoModelForSequenceClassification.from_pretrained(
        str(source(name)), num_labels=3, id2label={i:k for k,i in LABELS.items()},
        label2id=LABELS, output_loading_info=True, dtype=torch.float32, weights_only=True)
    assert all(k.startswith(('classifier.', 'pooler.', 'pre_classifier.')) for k in info['missing_keys']),info
    model.requires_grad_(False).eval()
    distil = name=='DistilBERT'
    encoder = model.distilbert.transformer if distil else model.deberta.encoder
    head = model.pre_classifier if distil else model.pooler
    for module in [encoder.layer[-2:],head,model.classifier]:
        module.requires_grad_(True)
    return model.to(DEVICE)


def groups(model):
    if hasattr(model,'distilbert'):
        return model.distilbert.transformer.layer[-2:],model.pre_classifier
    return model.deberta.encoder.layer[-2:], model.pooler


def forward_tail(model,x,mask):
    x, mask = x.to(DEVICE),mask.to(DEVICE)
    layers, head = groups(model)
    if hasattr(model,'distilbert'):
        bias = mask_for(mask,x.dtype)
        for layer in layers:
            x = layer(x,attention_mask=bias)
        pooled = torch.relu(head(x[:,0]))
    else:
        enc = model.deberta.encoder
        bias, pos, emb = enc.get_attention_mask(mask),enc.get_rel_pos(x),enc.get_rel_embedding()
        for layer in layers:
            x = layer(x,bias,relative_pos=pos,rel_embeddings=emb)[0]
        pooled = head(x)
    return model.classifier(model.dropout(pooled))


@torch.no_grad()
def encode(model,name,task,part):
    rows,_ = load_data(task,part)
    sequences, lengths = tokenize(name,rows.text.tolist(),LIMIT[task])
    order = np.argsort(np.minimum(lengths,LIMIT[task]),kind='stable')
    bs = 24 if task=='reviews' else 96
    multiple = 16 if task=='reviews' else 8
    model.eval()
    blocks = []
    enc = model.distilbert.transformer if hasattr(model,'distilbert') else model.deberta.encoder
    for start in range(0,len(order),bs):
        idx = order[start:start+bs]
        width = ((len(sequences[idx[-1]])+multiple-1)//multiple)*multiple
        padded = np.zeros((len(idx),width),dtype=np.int64)
        for i,j in enumerate(idx):
            padded[i,:len(sequences[j])] = sequences[j]
        ids = torch.from_numpy(padded).to(DEVICE)
        mask = ids.ne(0).long()
        # Evaluate the frozen prefix only. Restore the full encoder before training.
        layers = enc.layer
        try:
            enc.layer = layers[:-2]
            x = model.base_model(input_ids=ids,attention_mask=mask).last_hidden_state
        finally:
            enc.layer = layers
        if start==0:
            full = model(input_ids=ids,attention_mask=mask).logits
            torch.testing.assert_close(forward_tail(model,x,mask),full,atol=1e-4,rtol=1e-4)
        blocks.append((idx,x.cpu(),mask.cpu(),torch.tensor(rows.label_id.values[idx])))
    print(name,task,part,len(rows),'truncated',int((lengths>LIMIT[task]).sum()),flush=True)
    return rows,blocks,int((lengths>LIMIT[task]).sum())


@torch.no_grad()
def predict(model,blocks):
    model.eval()
    pred = np.empty(sum(len(b[0]) for b in blocks),dtype=int)
    for idx,x,mask,_ in blocks:
        pred[idx] = forward_tail(model,x,mask).argmax(-1).cpu().numpy()
    return pred


def fit(name,task):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    dest = SAVE/name/task
    dest.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    model = initialize(name)
    layers, head = groups(model)
    params = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    print(name,task,DEVICE,count,flush=True)
    train,blocks,trunc = encode(model,name,task,'train')
    val,valid,_ = encode(model,name,task,'validation')
    weights = np.sqrt(len(train)/(3*np.bincount(train.label_id)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights,device=DEVICE,dtype=torch.float32))
    opt = torch.optim.AdamW([{'params':layers.parameters(),'lr':4e-5},
                            {'params':head.parameters(),'lr':1e-4},
                            {'params':model.classifier.parameters(),'lr':3e-4}],weight_decay=.01)
    steps = len(blocks)*EPOCHS
    scheduler = get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    best,best_epoch = -1,0
    history = []
    for epoch in range(1,EPOCHS+1):
        model.train()
        total = torch.zeros((),device=DEVICE)
        for i in rng.permutation(len(blocks)):
            _,x,mask,y = blocks[i]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(forward_tail(model,x,mask),y.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            total += loss.detach()
        pred = predict(model,valid)
        row = dict(epoch=epoch,train_loss=total.item()/len(blocks),**metrics(val.label_id,pred),
                   seconds=time.perf_counter()-start)
        print(name,task,row,flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(REPORT/f'{name}_{task}_history.csv',index=False)
        if row['macro_f1']>best:
            best,best_epoch = row['macro_f1'],epoch
            torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
                       dest/'best.pt')
            (dest/'config.json').write_text(json.dumps(dict(epoch=epoch,weights=weights.tolist(),
                source=SOURCES[name],device=DEVICE,labels=LABELS,validation_macro_f1=best,
                trainable=count,train_truncated=trunc,max_length=LIMIT[task]),indent=2))
        elif epoch-best_epoch>=2:
            break
    print(name,task,'selected epoch',best_epoch,flush=True)


def train(name):
    for task in TASKS:
        fit(name,task)
        gc.collect()
        if DEVICE=='mps':
            torch.mps.empty_cache()


def restore(name,task):
    folder = SAVE/name/task
    meta = json.loads((folder/'config.json').read_text())
    assert tuple(meta['source'])==SOURCES[name] and meta['labels']==LABELS
    model = initialize(name)
    state = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert set(state)=={n for n,p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(state,strict=False)
    return model.eval()


@torch.no_grad()
def classify(name, task, texts):
    model = restore(name,task)
    sequences,_ = tokenize(name,texts,LIMIT[task])
    ids = nn.utils.rnn.pad_sequence([torch.tensor(s) for s in sequences],batch_first=True).to(DEVICE)
    scores = model(input_ids=ids,attention_mask=ids.ne(0).long()).logits.softmax(-1)
    result = pd.DataFrame(scores.cpu().numpy(),columns=list(LABELS))
    result['prediction'] = result.idxmax(axis=1)
    return result


def evaluate(name,task):
    model = restore(name,task)
    history = pd.read_csv(REPORT/f'{name}_{task}_history.csv')
    for part in ['validation','test']:
        rows,blocks,truncated = encode(model,name,task,part)
        pred = predict(model,blocks)
        stats = metrics(rows.label_id,pred)
        print(name,task,part,stats,flush=True)
        if part=='validation':
            assert np.isclose(history.macro_f1.max(),stats['macro_f1'],atol=.0001)
        out = rows[[k for k in ['review_id','sentence_id','label'] if k in rows]].copy()
        out['prediction'] = np.array(list(LABELS))[pred]
        out.to_csv(SAVE/name/task/f'{part}.csv',index=False)
        del blocks


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','evaluate','all'])
    parser.add_argument('--model',choices=list(SOURCES))
    args = parser.parse_args()
    names = [args.model] if args.model else list(SOURCES)
    if args.action in ['train','all']:
        for name in names:
            train(name)
    if args.action in ['evaluate','all']:
        for name in names:
            for task in TASKS:
                evaluate(name,task)
                gc.collect()
                if DEVICE=='mps':
                    torch.mps.empty_cache()
