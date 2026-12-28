"""Two independent partial BERT fine-tunes using the notebook 03 partitions."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'.bert_deps'))
import json, time, gc
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import BertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, precision_recall_fscore_support
from preprocess import bert_batch, OUT, SPLITS, LABELS, REVISION

SAVE = ROOT/'artifacts/bert'
REPORT = ROOT/'reports/bert'
BASE = Path.home()/'.cache/huggingface/hub/models--bert-base-uncased/snapshots'/REVISION
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEVICE != 'cpu' else torch.float32
TASKS = ['reviews','sentences']
EPOCHS = 4


def load_data(task, part):
    rows = pd.read_csv(SPLITS/f'{task}_{part}.csv', keep_default_na=False)
    with np.load(OUT/task/f'{part}_bert.npz') as z:
        data = dict(z)
    assert np.array_equal(data['labels'], rows.label.map(LABELS))
    manifest = pd.read_csv(SPLITS/'review_manifest.csv').set_index('review_id')
    assert manifest.loc[rows.review_id, 'split'].eq(part).all()
    ref = pd.read_csv(ROOT/'artifacts/traditional_ml'/task/f'linear_svm.{part}.csv') if part!='train' else None
    if ref is not None:
        for col in ref.columns.drop('prediction'):
            assert np.array_equal(rows[col], ref[col])
    return rows, data


def base_model():
    model, info = BertForSequenceClassification.from_pretrained(
        str(BASE) if BASE.exists() else 'bert-base-uncased', revision=REVISION,
        num_labels=3, id2label={i:k for k,i in LABELS.items()}, label2id=LABELS,
        output_loading_info=True, attn_implementation='sdpa')
    assert set(info['missing_keys']) == {'classifier.weight','classifier.bias'}, info
    model.requires_grad_(False).eval()
    for module in [model.bert.encoder.layer[10:], model.bert.pooler, model.classifier]:
        module.requires_grad_(True)
    return model


def mask_for(mask, dtype):
    return (1-mask[:,None,None,:].to(dtype))*torch.finfo(dtype).min


@torch.no_grad()
def encode(model, task, part):
    """Keep frozen outputs in host memory for reuse during training."""
    start = time.perf_counter()
    rows, data = load_data(task,part)
    order = np.argsort(np.diff(data['offsets']), kind='stable')
    blocks = []
    # Length buckets limit padding while leaving some variation inside batches.
    batch_size = 24 if task=='reviews' else 96
    for pos in range(0,len(order),batch_size):
        idx = order[pos:pos+batch_size]
        batch = bert_batch(data,idx)
        ids,mask,y = [torch.from_numpy(v) for v in batch.values()]
        x = model.bert.embeddings(input_ids=ids.to(DEVICE))
        attention = mask_for(mask.to(DEVICE),x.dtype)
        for layer in model.bert.encoder.layer[:10]:
            x = layer(x,attention)
        blocks.append((idx,x.cpu(),mask,y))
        if len(blocks)%100==0:
            print(task,part,'encoded',pos+len(idx),round(time.perf_counter()-start,1),'s',flush=True)
    print(task,part,len(rows),'encoded',round(time.perf_counter()-start,1),'s',flush=True)
    return rows,blocks


def logits(model, x, mask):
    x = x.to(DEVICE,dtype=torch.float32)
    attention = mask_for(mask.to(DEVICE),x.dtype)
    for layer in model.bert.encoder.layer[10:]:
        x = layer(x,attention)
    return model.classifier(model.dropout(model.bert.pooler(x)))


@torch.no_grad()
def predict(model, blocks):
    model.eval()
    result = np.empty(sum(len(b[0]) for b in blocks),dtype=int)
    for idx,x,mask,_ in blocks:
        result[idx] = logits(model,x,mask).argmax(-1).cpu().numpy()
    return result


def metrics(y, pred):
    scores = f1_score(y,pred,labels=[0,1,2],average=None,zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),macro_f1=scores.mean(),neutral_f1=scores[1],
                weighted_f1=f1_score(y,pred,average='weighted'))


def fit(task):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    dest = SAVE/task
    dest.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = base_model().to(DEVICE)
    model.bert.embeddings.to(DTYPE)
    layers = model.bert.encoder.layer
    layers[:10].to(DTYPE)
    print(DEVICE,task,'trainable',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    train, blocks = encode(model,task,'train')
    val, valid = encode(model,task,'validation')
    weights = np.sqrt(len(train)/(3*np.bincount(train.label_id)))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights,device=DEVICE,dtype=torch.float32))
    opt = torch.optim.AdamW([{'params':layers[10:].parameters(),'lr':4e-5},
                            {'params':model.bert.pooler.parameters(),'lr':1e-4},
                            {'params':model.classifier.parameters(),'lr':3e-4}],weight_decay=.01)
    steps = len(blocks)*EPOCHS
    scheduler = get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    best, best_epoch = -1,0
    history = []
    for epoch in range(1,EPOCHS+1):
        model.train()
        total = torch.zeros((),device=DEVICE)
        for i in rng.permutation(len(blocks)):
            _,x,mask,y = blocks[i]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(logits(model,x,mask),y.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            scheduler.step()
            total += loss.detach()
        pred = predict(model,valid)
        row = dict(epoch=epoch,train_loss=total.item()/len(blocks),**metrics(val.label_id,pred),
                   seconds=time.perf_counter()-start)
        print(task,row,flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(REPORT/f'{task}_history.csv',index=False)
        if row['macro_f1'] > best:
            best, best_epoch = row['macro_f1'],epoch
            torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
                       dest/'best.pt')
            (dest/'config.json').write_text(json.dumps(dict(epoch=epoch,weights=weights.tolist(),
                revision=REVISION,device=DEVICE,labels=LABELS,validation_macro_f1=best),indent=2))
        elif epoch-best_epoch>=2:
            break
    print(task,'selected epoch',best_epoch,flush=True)


def train_all():
    for task in TASKS:
        fit(task)
        gc.collect()
        if DEVICE=='mps':
            torch.mps.empty_cache()


def restore(task):
    folder = SAVE/task
    info = json.loads((folder/'config.json').read_text())
    assert info['revision']==REVISION and info['labels']==LABELS
    model = base_model()
    state = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert set(state)=={k for k,p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(state,strict=False)
    return model.to(DEVICE).eval()


@torch.no_grad()
def classify(task, texts):
    """Classify a small batch of raw inputs. Softmax scores are uncalibrated."""
    from tokenizers import Tokenizer
    config = json.loads((OUT/'config.json').read_text())
    assert config['revision'] == REVISION and config['labels'] == LABELS
    tok = Tokenizer.from_file(str(OUT/'tokenizer.json'))
    tok.enable_truncation(max_length=config['limits'][task])
    tok.enable_padding()
    batch = tok.encode_batch(texts)
    ids = torch.tensor([e.ids for e in batch],device=DEVICE)
    mask = torch.tensor([e.attention_mask for e in batch],device=DEVICE)
    scores = restore(task)(input_ids=ids, attention_mask=mask).logits.softmax(-1)
    result = pd.DataFrame(scores.cpu().numpy(), columns=list(LABELS))
    result['prediction'] = result.idxmax(axis=1)
    return result


def evaluate_all():
    metrics_rows, detail = [], []
    for task in TASKS:
        model = restore(task)
        model.bert.embeddings.to(DTYPE)
        model.bert.encoder.layer[:10].to(DTYPE)
        history = pd.read_csv(REPORT/f'{task}_history.csv')
        best = history.loc[history.macro_f1.idxmax()]
        assert best.epoch == json.loads((SAVE/task/'config.json').read_text())['epoch']
        for part in ['validation','test']:
            rows, blocks = encode(model,task,part)
            pred = predict(model,blocks)
            stats = metrics(rows.label_id,pred)
            if part=='validation':
                assert np.isclose(stats['macro_f1'],best.macro_f1,atol=.002)
            print(task,part,stats,flush=True)
            metrics_rows.append(dict(task=task,split=part,model='BERT',**stats))
            out = rows[[k for k in ['review_id','sentence_id','label'] if k in rows]].copy()
            out['prediction'] = np.array(list(LABELS))[pred]
            out.to_csv(SAVE/task/f'{part}.csv',index=False)
            p,r,f,n = precision_recall_fscore_support(rows.label_id,pred,labels=[0,1,2],zero_division=0)
            cm = confusion_matrix(rows.label_id,pred,labels=[0,1,2])
            for i,key in enumerate(LABELS):
                detail.append(dict(task=task,split=part,model='BERT',label=key,precision=p[i],
                    recall=r[i],f1=f[i],support=n[i],**{f'pred_{k}':cm[i,j] for j,k in enumerate(LABELS)}))
            del blocks
        del model
    baseline = REPORT.parent/'traditional_ml'
    for name,records in [('metrics',metrics_rows),('class_metrics',detail)]:
        old = pd.read_csv(baseline/f'{name}.csv')
        new = pd.DataFrame(records)
        combined = pd.concat([old[new.columns],new],ignore_index=True)
        combined.to_csv(REPORT/f'{name}.csv',index=False)


if __name__ == '__main__':
    train_all()
    evaluate_all()
