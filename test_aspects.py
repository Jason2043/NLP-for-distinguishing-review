import unittest
import pandas as pd
from aspect_sentiment import targets, OUT
from aspect_reports import collapse


class TestAspects(unittest.TestCase):
    def test_overlapping_terms(self):
        text = 'The ground crew helped with seat selection and delayed baggage.'
        self.assertEqual([k for k,*_ in targets(text)],['Ground service','Booking & website','Baggage'])
        self.assertEqual(list(targets('My luggage was delayed.')),[('Baggage','luggage',3,10)])
        self.assertEqual(list(targets('A happy honeymoon.')),[])

    def test_review_weighting(self):
        frame = pd.DataFrame({'review_id':[1]*5,'aspect':['meal']*3+['crew']*2,
                              'sentiment':['positive','positive','negative','neutral','positive']})
        d = collapse(frame)
        self.assertEqual(dict(zip(d.aspect,d.sentiment)),{'meal':'mixed','crew':'positive'})

    def test_demo(self):
        demo = pd.read_csv(OUT/'demo.csv')
        self.assertEqual(demo.sentiment.tolist(),['positive','negative','negative','negative','positive'])
