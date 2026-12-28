"""Find explicit airline service targets, then classify each sentence–target pair."""
import sys, re, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.bert_deps'))
import numpy as np
import pandas as pd

DATA = ROOT/'data'
OUT = DATA/'processed/aspects'
REPORT = ROOT/'reports/aspects'
MODEL = 'yangheng/deberta-v3-base-absa-v1.1'
REV = '10c9dff335a44073e1352360c3a7bc54dc58eb01'
LABELS = ['negative','neutral','positive']
# Longer expressions take precedence over shorter overlapping terms.
TERMS = {
 'Cabin crew': r'cabin (?:crew|staff|attendants?|service)|flight (?:attendants?|stewards?|staff)|air hostess(?:es)?|steward(?:ess(?:es)?|s)?|purser|crew(?: members?)?',
 'Food & drinks': r'food(?: and (?:drinks|beverages))?|meals?|catering|breakfast|lunch|dinner|snacks?|beverages?|drinks?|wine|coffee|champagne|sandwich(?:es)?|vegetarian options?',
 'Seat comfort': r'seat(?:s|ing)?(?! (?:selection|reservation|assignment|allocation|numbers?|fees?|charge|belt|map))|leg[ -]?room|reclin(?:e|ing)|seat pitch|armrests?|headrests?|footrests?|lie[ -]?flat beds?|cushions?',
 'Delays & punctuality': r'(?:flight |departure |arrival )?delays?|delayed|punctual(?:ity)?|on[ -]time|(?:arrived|departed|landed|took off|departing|arriving) (?:[\d.]+ (?:hours?|minutes?|mins?|hrs?) )?(?:late|early|ahead of schedule)|(?:late|early) (?:departure|arrival)|behind schedule|missed (?:my |our |the |a )?connection',
 'Baggage': r'(?:checked |lost |delayed |missing |damaged |cabin |hand |excess )?(?:luggage|baggage|suitcases?|bags?)|carry[ -]?ons?|overhead (?:bins?|lockers?)',
 'Check-in': r'(?:online |airport )?check[ -]?in(?: (?:staff|agents?|counters?|desk|kiosks?))?|checked in|checking in|bag drop',
 'Boarding': r'(?:priority |denied |disorganized )?boarding(?! passes?\b| pass\b)(?: (?:process|gate|staff|agents?))?|gate (?:agents?|staff)|disembarkation|deplaning',
 'Ground service': r'(?:airport|ground) (?:crew|staff|personnel|service|agents?|handling)|ground handling staff',
 'Customer support': r'customer (?:service|support|care|relations)(?: (?:team|agents?|staff))?|call cent(?:er|re)s?|helplines?|support (?:team|staff|agents?)|contact cent(?:er|re)s?|live chat|phone support',
 'Refunds & disruptions': r'refund(?:s|ed|ing)?|reimburs(?:e|ed|ement|ements)|compensation|cancel(?:led|ed|lations?|ing|ling)|re[ -]?book(?:ing|ed)?|reschedul(?:ing|ed)|flight changes?',
 'Entertainment': r'(?:in[ -]?flight )?entertainment(?: system)?|ife|movies?|films?|headphones?|headsets?|earphones?|tv screens?|seatback screens?|touchscreens?',
 'Wi-Fi & power': r'wi[ -]?fi|internet(?: access)?|usb (?:ports?|sockets?)|power (?:sockets?|outlets?)|charging ports?',
 'Cleanliness & restrooms': r'cleanliness|hygiene|(?:dirty|clean|filthy|spotless) (?:cabin|aircraft|plane|toilets?|bathrooms?|lavator(?:y|ies))|toilets?|lavator(?:y|ies)|bathrooms?|(?:cabin|aircraft|plane) (?:was|is|looked) (?:very |extremely )?(?:clean|dirty|spotless|filthy)',
 'Value & fares': r'value (?:for (?:the )?money|for (?:the )?price)|good value|poor value|worth (?:the |every )?(?:price|money|penny)|overpriced|ticket prices?|airfares?|fares?|prices?|pricing|expensive|affordable|cheap(?:er|est)?',
 'Booking & website': r'web[ -]?site|(?:mobile |airline )?app|online booking|booking (?:system|process|site|experience|engine)|seat (?:selection|reservation|assignment|allocation|map)|reservation system',
 'Lounge': r'(?:business class |airport |first class )?lounges?(?: access)?',
}
PATTERNS = {k:re.compile(r'(?<!\w)(?:'+v+r')(?!\w)',re.I) for k,v in TERMS.items()}


def targets(text):
    candidates = [(m.start(),m.end(),k) for k,p in PATTERNS.items() for m in p.finditer(text)]
    end = 0
    seen = set()
    for a,b,k in sorted(candidates,key=lambda x:(x[0],-x[1])):
        if a<end:
            continue
        end=b
        target=text[a:b]
        if k=='Delays & punctuality' and target.lower().startswith('delay'):
            # Avoid counting an explicitly delayed bag or refund as a flight delay.
            if re.search(r'\b(?:bags?|baggage|luggage|refunds?|suitcases?) (?:was |were |is |are )?(?:severely |also )?$',text[:a],re.I):
                continue
        if (k,target.casefold()) not in seen:
            seen.add((k,target.casefold()))
            yield k,target,a,b


def extract(rows):
    hits = [(r.review_id,r.sentence_id,k,t,a,b,r.sentence)
            for r in rows.itertuples() for k,t,a,b in targets(r.sentence)]
    return pd.DataFrame(hits,columns=['review_id','sentence_id','aspect','target','start','end','sentence'])


def load_model():
    import torch, sentencepiece as sp
    from transformers import AutoModelForSequenceClassification
    from huggingface_hub import snapshot_download
    folder = Path.home()/'.cache/huggingface/hub'/('models--'+MODEL.replace('/','--'))/'snapshots'/REV
    if not (folder/'model.safetensors').exists():
        folder = Path(snapshot_download(MODEL,revision=REV,allow_patterns=['*.json','spm.model','model.safetensors']))
    tok = sp.SentencePieceProcessor(model_file=str(folder/'spm.model'))
    assert [tok.id_to_piece(i) for i in range(3)]==['[PAD]','[CLS]','[SEP]']
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    model,info = AutoModelForSequenceClassification.from_pretrained(str(folder),use_safetensors=True,
        output_loading_info=True,dtype=torch.float32)
    assert not info['missing_keys'] and not info.get('mismatched_keys'),info
    assert [model.config.id2label[i].lower() for i in range(3)]==LABELS
    return model.eval().to(device),tok,device


def score(hits,engine):
    import torch
    if hits.empty:
        return hits.assign(sentiment='',score=np.nan,**{k:np.nan for k in LABELS})
    model,tok,device = engine
    sentences = tok.encode(hits.sentence.tolist(),num_threads=4)
    terms = tok.encode(hits.target.tolist(),num_threads=4)
    pairs = [[1]+s+[2]+t+[2] for s,t in zip(sentences,terms)]
    lengths=np.array(list(map(len,pairs)))
    if lengths.max()>model.config.max_position_embeddings:
        raise ValueError('Split the long sentence before scoring to preserve its target.')
    order=np.argsort(lengths,kind='stable')
    probs=np.empty((len(hits),3),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(order),80):
            idx=order[start:start+80]
            width=int((lengths[idx].max()+7)//8*8)
            ids=np.zeros((len(idx),width),dtype=np.int64)
            for j,i in enumerate(idx):
                ids[j,:lengths[i]]=pairs[i]
            x=torch.from_numpy(ids).to(device)
            probs[idx]=model(input_ids=x,attention_mask=x.ne(0).long()).logits.softmax(-1).cpu().numpy()
            if start%8000==0 and len(order)>8000:
                print(start,len(order),flush=True)
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
    scored=hits.assign(sentiment=np.array(LABELS)[probs.argmax(1)],score=probs.max(1))
    scored[LABELS]=probs
    return scored


def analyze(text,engine=None):
    from nltk.tokenize import PunktTokenizer
    import nltk
    nltk.data.path.insert(0,str(DATA/'nltk_data'))
    chunks=PunktTokenizer('english').tokenize(text)
    rows=pd.DataFrame({'review_id':0,'sentence_id':range(len(chunks)),'sentence':chunks})
    hits=extract(rows)
    return score(hits,(engine or load_model()) if len(hits) else None)


def corpus():
    manifest=pd.read_csv(DATA/'splits/review_manifest.csv')
    active=manifest.loc[manifest.split.isin(['train','validation','test']),'review_id']
    s=pd.read_csv(DATA/'processed/sentences_labeled.csv',usecols=['review_id','sentence_id','sentence','annotation_holdout'],keep_default_na=False)
    s=s[s.review_id.isin(active)]
    assert not s.annotation_holdout.any() and s.review_id.nunique()==len(active)
    return s


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    hits=extract(corpus())
    print(len(hits),'targets',hits.sentence_id.nunique(),'sentences',flush=True)
    engine=load_model()
    demo=analyze('The cabin crew were wonderful, but the food was awful. The seats were uncomfortable and the flight was delayed by three hours. The baggage arrived safely.',engine)
    print(demo[['target','sentiment','score']],flush=True)
    demo.to_csv(OUT/'demo.csv',index=False)
    scored=score(hits,engine)
    scored.to_csv(OUT/'mentions.csv',index=False)
    (OUT/'model.json').write_text(json.dumps(dict(model=MODEL,revision=REV,device=engine[-1],terms=TERMS),indent=2))


if __name__=='__main__':
    run()
