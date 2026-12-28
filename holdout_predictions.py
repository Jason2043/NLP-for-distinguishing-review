"""Build local holdout predictions without ever reading the human label column."""
from pathlib import Path
import subprocess, sys
import pandas as pd
ROOT = Path(__file__).resolve().parent
DEST = ROOT/'artifacts/human_validation'
QUEUE = ROOT/'data/annotated/sentence_review.csv'
IDS = ['sentence_id','review_id']
LABELS = ['negative','neutral','positive']


def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(QUEUE,usecols=IDS+['sentence'],keep_default_na=False)
    assert len(df)==1000 and df.review_id.is_unique and df.sentence_id.is_unique
    split = pd.read_csv(ROOT/'data/splits/review_manifest.csv').set_index('review_id')
    assert split.loc[df.review_id,'split'].eq('annotation').all()
    lookup = pd.read_csv(ROOT/'data/processed/sentences_labeled.csv',keep_default_na=False)
    matched = df.merge(lookup[IDS+['sentence','sentence_label_auto']],on=IDS+['sentence'],validate='1:1')
    assert len(matched)==len(df)
    df.rename(columns={'sentence':'text'}).to_csv(DEST/'inputs.csv',index=False)
    result = df[IDS].copy()
    result['VADER'] = matched.sentence_label_auto
    import joblib
    folder = ROOT/'artifacts/traditional_ml/sentences'
    vec = joblib.load(ROOT/'artifacts/preprocessing/sentences/tfidf.joblib')
    x = vec.transform(df.sentence)
    for name in ['Multinomial NB','Logistic regression','Linear SVM','Random forest']:
        model = joblib.load(folder/(name.lower().replace(' ','_')+'.joblib'))
        result[name] = [LABELS[i] for i in model.predict(x)]
    result.to_csv(DEST/'classic.csv',index=False)


def encoders(df):
    import torch
    from bert_finetuning import restore,DEVICE,OUT
    from tokenizers import Tokenizer
    from transformer_comparison import restore as other, tokenize
    result = df[IDS].copy()
    for name in ['BERT','DistilBERT','DeBERTa-v3']:
        print(name,flush=True)
        if name=='BERT':
            tok = Tokenizer.from_file(str(OUT/'tokenizer.json'))
            tok.enable_truncation(max_length=64)
            batch = [e.ids for e in tok.encode_batch(df.text.tolist())]
            model = restore('sentences')
        else:
            batch,_ = tokenize(name,df.text.tolist(),64)
            model = other(name,'sentences')
        predictions = []
        with torch.no_grad():
            for start in range(0,len(batch),48):
                ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(row) for row in batch[start:start+48]],batch_first=True).to(DEVICE)
                logits = model(input_ids=ids,attention_mask=ids.ne(0).long()).logits
                assert torch.isfinite(logits).all()
                predictions.extend([LABELS[i] for i in logits.argmax(-1).tolist()])
        result[name] = predictions
        del model
    result.to_csv(DEST/'encoders.csv',index=False)


def llm():
    from llm_classification import get_folder,run,Tokenizer
    from mlx_lm.utils import load_model
    folder = get_folder()
    model,_ = load_model(folder)
    model.eval()
    tok = Tokenizer.from_file(str(folder/'tokenizer.json'))
    for mode in ['zero','few']:
        run(model,tok,'sentences',mode,True,input_path=DEST/'inputs.csv',output_dir=DEST)


def main():
    prepare()
    for kind in ['encoders','llm']:
        subprocess.run([sys.executable,__file__,kind],check=True)
    result = pd.read_csv(DEST/'classic.csv')
    for name in ['encoders','zero','few']:
        part = pd.read_csv(DEST/f'{name}.csv')
        assert part[IDS].equals(result[IDS])
        if name=='encoders':
            result = result.join(part.drop(columns=IDS))
        else:
            result['Qwen zero-shot' if name=='zero' else 'Qwen three-shot'] = part.prediction
    assert result.shape==(1000,12) and result.drop(columns=IDS).isin(LABELS).all().all()
    result.to_csv(DEST/'predictions.csv',index=False)
    print('Verified 10 prediction columns for 1,000 reserved sentences.')


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    elif sys.argv[1]=='llm':
        llm()
    else:
        encoders(pd.read_csv(DEST/'inputs.csv',keep_default_na=False))
