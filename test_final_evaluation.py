import unittest
from final_evaluation import *
from overlap_check import shingles
from preprocess import key


class TestEvaluation(unittest.TestCase):
    def test_external_integrity(self):
        reviews=inputs('reviews')
        sentences=inputs('sentences')
        for df,file,field in [(reviews,'airlines_clean','text'),(sentences,'sentences_labeled','sentence')]:
            corpus=pd.read_csv(DATA/f'processed/{file}.csv', usecols=[field],keep_default_na=False)
            self.assertFalse(key(df.text).isin(key(corpus[field])).any())
            self.assertTrue(df.review_id.is_unique)
        self.assertTrue(sentences.review_id.isin(reviews.review_id).all())
        self.assertEqual(set(reviews.rating[reviews.label=='neutral']),{3})
        self.assertTrue(reviews.rating[reviews.label=='negative'].le(2).all())
        self.assertTrue(reviews.rating[reviews.label=='positive'].ge(4).all())
        self.assertEqual(shingles('Good service was appreciated here.'),shingles('GOOD service was appreciated here!'))

    def test_selection_and_delta(self):
        for task in TASKS:
            rows=matched(task,'validation')
            stats,_=measures(task,'validation',rows)
            self.assertEqual(choose(stats)['primary'],stats.loc[stats.macro_f1.idxmax(),'model'])
            self.assertIn(choose(stats)['cpu_fallback'],CLASSIC)
        rows=matched('reviews','test')
        table,_=measures('reviews','test',rows)
        f=table.set_index('model').macro_f1
        for r in paired(rows,'DeBERTa-v3','reviews').itertuples():
            self.assertAlmostEqual(r.delta,f[r.selected]-f[r.comparison])

    def test_complete_reports(self):
        results,plan=evaluate()
        for task in TASKS:
            tab=results['metrics'].query("task==@task and domain=='Singapore strict'")
            self.assertEqual(set(tab.model),set(TRAINED+QWEN+['Always positive']+(['VADER'] if task=='reviews' else [])))
            self.assertEqual(tab.n.nunique(),1)
            self.assertFalse(tab.isna().any().any())
            self.assertTrue((results['intervals'].query("task==@task").selected==plan[task]['primary']).all())
