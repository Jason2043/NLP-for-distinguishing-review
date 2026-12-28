"""Reproducible text-only features. Run after sentiment_labels.py."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = DATA / "splits"
OUT = ROOT / "artifacts" / "preprocessing"
PARTS = ("train", "validation", "test")
LABELS = {"negative": 0, "neutral": 1, "positive": 2}
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
SEED = 42


def key(text):
    return text.str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()


def split_data():
    r = pd.read_csv(DATA / "processed/reviews_labeled.csv")
    s = pd.read_csv(DATA / "processed/sentences_labeled.csv")
    legacy = pd.read_csv(DATA / "raw/singapore_airlines_reviews.csv", usecols=["text"])
    r["legacy_match"] = key(r.text).isin(key(legacy.text))
    assert r.review_id.is_unique and key(r.text).is_unique and s.sentence_id.is_unique
    assert set(s.review_id) == set(r.review_id)
    r["split"] = "legacy_overlap"
    r.loc[r.annotation_holdout, "split"] = "annotation"
    pool = r.loc[~(r.annotation_holdout | r.legacy_match)]
    strata = r.airline + "|" + r.review_label_rating
    train, rest = train_test_split(pool.index, test_size=.30, random_state=SEED,
                                   stratify=strata.loc[pool.index])
    val, test = train_test_split(rest, test_size=.50, random_state=SEED,
                                 stratify=strata.loc[rest])
    for part, ids in zip(PARTS, (train, val, test)):
        r.loc[ids, "split"] = part
    s["split"] = s.review_id.map(r.set_index("review_id").split)
    assert s.annotation_holdout.equals(s.split.eq("annotation"))
    # Keep repeated sentences in the most protected partition only.
    priority = s.split.map(dict(train=0, validation=1, test=2, legacy_overlap=3, annotation=4))
    normalized = key(s.sentence)
    conflict = priority.lt(priority.groupby(normalized).transform("max"))
    fragment = ~s.sentence.str.contains(r"[^\W_]", regex=True)
    s["status"] = np.select([~s.split.isin(PARTS), fragment, conflict],
                            ["reserved", "no_words", "cross_split_repeat"], default="use")
    selected = s.status.eq("use")
    assert s.loc[selected].groupby(normalized).split.nunique().max() == 1
    assert not normalized[selected].isin(normalized[~s.split.isin(PARTS)]).any()
    SPLITS.mkdir(exist_ok=True)
    r[["review_id","split","legacy_match","review_label_rating"]].to_csv(
        SPLITS / "review_manifest.csv", index=False)
    s[["sentence_id","review_id","split","status"]].to_csv(
        SPLITS / "sentence_manifest.csv", index=False)
    return r, s


def tokenizer():
    cached = OUT / "tokenizer.json"
    local = Path.home()/".cache/huggingface/hub/models--bert-base-uncased/snapshots"/REVISION/"tokenizer.json"
    if cached.exists() or local.exists():
        tok = Tokenizer.from_file(str(cached if cached.exists() else local))
    else:
        tok = Tokenizer.from_pretrained("bert-base-uncased", revision=REVISION)
    tok.no_padding()
    tok.no_truncation()
    tok.save(str(cached))
    return tok


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    r, s = split_data()
    tok = tokenizer()
    stats = []
    config = dict(seed=SEED, labels=LABELS, model="bert-base-uncased", revision=REVISION,
                  pad_id=tok.token_to_id("[PAD]"), limits={})
    for task, frame, text, target in [
        ("reviews", r, "text", "review_label_rating"),
        ("sentences", s.loc[s.status.eq("use")], "sentence", "sentence_label_auto")]:
        folder = OUT / task
        folder.mkdir(exist_ok=True)
        # Keep contractions, negations, one-letter words and punctuation cues.
        vec = TfidfVectorizer(token_pattern=r"(?u)\w+(?:['’]\w+)*|[!?]+",
                              ngram_range=(1,2), min_df=2, max_features=50000,
                              sublinear_tf=True, dtype=np.float32)
        for part in PARTS:
            rows = frame.loc[frame.split.eq(part)]
            columns = ["review_id"] + (["sentence_id"] if task == "sentences" else [])
            table = rows[columns].copy()
            table["text"] = rows[text]
            table["label"] = rows[target]
            table["label_id"] = table.label.map(LABELS)
            assert table.label_id.notna().all() and set(table.label) == set(LABELS)
            table.to_csv(SPLITS / f"{task}_{part}.csv", index=False)
            texts = table.text.tolist()
            if part == "train":
                matrix = vec.fit_transform(texts)
                joblib.dump(vec, folder/"tfidf.joblib", compress=3)
            else:
                matrix = vec.transform(texts)
            sparse.save_npz(folder/f"{part}_tfidf.npz", matrix)
            ids = [enc.ids for enc in tok.encode_batch(texts)]
            lengths = np.array(list(map(len, ids)))
            if part == "train":
                limit = min(512, int(np.ceil(np.percentile(lengths,95)/32)*32))
                config["limits"][task] = limit
            # Keep the final SEP after right truncation. Store unpadded sequences.
            packed = [x[:limit-1]+x[-1:] if len(x)>limit else x for x in ids]
            offsets = np.r_[0,np.cumsum(np.minimum(lengths,limit))]
            np.savez_compressed(folder/f"{part}_bert.npz",
                                ids=np.concatenate(packed).astype(np.int32), offsets=offsets,
                                lengths=lengths, labels=table.label_id.to_numpy())
            stats.append(dict(task=task, split=part, rows=len(table), features=matrix.shape[1],
                              zero_vectors=int((matrix.getnnz(axis=1)==0).sum()),
                              max_tokens=limit, truncated=int((lengths>limit).sum()),
                              truncated_pct=round(100*(lengths>limit).mean(),2)))
    (OUT/"config.json").write_text(json.dumps(config,indent=2))
    report = pd.DataFrame(stats)
    report.to_csv(ROOT/"reports/preprocessing.csv",index=False)
    return report


def bert_batch(packed, indices, pad_id=0):
    """Pass a loaded dict of arrays and row indices. Pad to the longest sequence."""
    offsets = packed["offsets"]
    seqs = [packed["ids"][offsets[i]:offsets[i+1]] for i in indices]
    ids = np.full((len(seqs),max(map(len,seqs))),pad_id,dtype=np.int64)
    mask = np.zeros_like(ids)
    for i, seq in enumerate(seqs):
        ids[i,:len(seq)] = seq
        mask[i,:len(seq)] = 1
    return dict(input_ids=ids, attention_mask=mask, labels=packed["labels"][list(indices)])


if __name__ == "__main__":
    print(build().to_string(index=False))
