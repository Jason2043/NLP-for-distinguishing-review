"""Prepare weak labels and a persistent, blinded annotation sample."""
from pathlib import Path
import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import PunktTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = DATA / 'processed'
QUEUE = DATA / 'annotated' / 'sentence_review.csv'
CLASSES = ['negative', 'neutral', 'positive']
nltk.data.path.insert(0, str(DATA / 'nltk_data'))


def rating_labels(values, low=4, high=7):
    if not values.isin(range(1, 11)).all():
        raise ValueError('Expected integer ratings from 1 through 10')
    return values.map(lambda r: 'negative' if r <= low else 'positive' if r >= high else 'neutral')


def polarity(score):
    return 'positive' if score >= .05 else 'negative' if score <= -.05 else 'neutral'


def sentence_table(reviews):
    tokenizer = PunktTokenizer('english')
    tokenizer._params.abbrev_types.update(['mr','mrs','dr','ms','e.g','i.e','etc','vs'])
    analyzer = SentimentIntensityAnalyzer()
    rows = []
    for rid, text in reviews[['review_id', 'text']].itertuples(index=False):
        for number, (start, end) in enumerate(tokenizer.span_tokenize(text), 1):
            body = text[start:end]
            score = analyzer.polarity_scores(body)['compound']
            rows.append((f'{rid}-{number}', rid, number, start, end, body, score, polarity(score)))
    return pd.DataFrame(rows, columns=['sentence_id','review_id','position','start','end',
                                       'sentence','vader_compound','sentence_label_auto'])


def annotation_sample(sentences, reviews):
    # Equal airline coverage, one eligible sentence per review. Reuse edits on rerun.
    keys = ['sentence_id','review_id','sentence']
    if QUEUE.exists():
        sample = pd.read_csv(QUEUE, keep_default_na=False)
        if (len(sample) != 1000 or not sample.review_id.is_unique
                or len(sample.merge(sentences[keys], on=keys)) != len(sample)):
            raise ValueError('Sample differs from current source. Check IDs and text. Edits preserved.')
        if not sample.human_label.isin(CLASSES + ['']).all():
            raise ValueError('Use lowercase sentiment labels or leave blank for adjudication.')
        return sample
    eligible = sentences.loc[sentences.sentence.str.split().str.len().ge(4)].copy()
    eligible = eligible.loc[~eligible.sentence.str.casefold().duplicated(keep=False)]
    eligible = eligible.merge(reviews[['airline','review_id']],on='review_id')
    sample = (eligible.sample(frac=1,random_state=42).drop_duplicates('review_id')
              .groupby('airline').head(100).sample(frac=1,random_state=43)[keys].copy())
    assert len(sample) == 1000
    sample['human_label'] = ''
    sample['notes'] = ''
    QUEUE.parent.mkdir(exist_ok=True, parents=True)
    sample.to_csv(QUEUE, index=False, mode='x')
    return sample


def run():
    reviews = pd.read_csv(OUT / 'airlines_clean.csv')
    reviews['review_label_rating'] = rating_labels(reviews.overall_rating)
    sentences = sentence_table(reviews)
    assert sentences.sentence_id.is_unique and set(sentences.review_id) == set(reviews.review_id)
    assert sentences.sentence_label_auto.isin(CLASSES).all()
    bodies = reviews.set_index('review_id').text.to_dict()
    assert all(bodies[r][a:b] == s for r,a,b,s in
               sentences[['review_id','start','end','sentence']].itertuples(index=False))
    sample = annotation_sample(sentences, reviews)
    for table in (reviews, sentences):
        table['annotation_holdout'] = table.review_id.isin(sample.review_id)
    sentences = sentences.merge(sample[['sentence_id','human_label']],how='left',on='sentence_id',
                                validate='one_to_one')
    reviews.to_csv(OUT / 'reviews_labeled.csv',index=False)
    sentences.to_csv(OUT / 'sentences_labeled.csv',index=False)
    return reviews, sentences, sample


if __name__ == '__main__':
    reviews, sentences, sample = run()
    print(reviews.review_label_rating.value_counts(), sentences.sentence_label_auto.value_counts())
