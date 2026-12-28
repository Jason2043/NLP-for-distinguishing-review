import unittest
import numpy as np
from explain_sentiment import merge_words, classic_explanations

class TestExplanation(unittest.TestCase):
    def test_offsets_and_spaces(self):
        vals,hits=merge_words('Bad bad seat!',[(0,3),(3,4),(4,7),(7,12),(12,13)],[1,.5,2,-2,-1])
        np.testing.assert_allclose(vals,[1,2.5,-3])
        self.assertEqual(hits.tolist(),[1,2,2])
    def test_shap_paths(self):
        for text,method in [('Good food','exact'),('These seats are too narrow for a long flight in economy class','permutation')]:
            for r in classic_explanations('reviews',text,'negative'):
                self.assertEqual(r['target'],'negative')
                self.assertEqual(r['algorithm'],method)
                self.assertLess(abs(r['residual']),1e-5)
