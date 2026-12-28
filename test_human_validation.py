import unittest, tempfile, shutil
from pathlib import Path
from annotation_app import create_app, QUEUE
from human_validation import evaluate


class TestQueue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'labels.csv'
        shutil.copy(QUEUE,self.path)
        self.client = create_app(self.path).test_client()
        self.report = Path(tmp.name)/'report'
        import pandas as pd
        rows = pd.read_csv(self.path,keep_default_na=False)
        rows['human_label'] = rows['review_status'] = rows['notes'] = ''
        rows.to_csv(self.path,index=False)

    def state(self):
        return self.client.get('/api/queue').get_json()

    def save(self,i,choice,version=None):
        s = self.state()
        return self.client.post('/api/save',json=dict(id=s['items'][i]['id'],choice=choice,
            notes='Testing 1, 2, 3',version=version or s['version']))

    def test_blind_and_safe(self):
        s = self.state()
        self.assertEqual(set(s['items'][0]),{'id','text','choice','notes'})
        self.assertEqual(self.save(0,'not valid').status_code,400)
        self.assertEqual(self.save(0,'negative').status_code,200)
        self.assertEqual(self.save(1,'positive',s['version']).status_code,409)
        self.assertEqual(create_app(self.path).test_client().get('/api/queue').json['items'][0]['choice'],'negative')
        self.assertTrue(self.path.with_suffix('.initial.csv').exists())
        self.assertEqual(self.save(0,'').status_code,200)
        self.assertEqual(self.state()['items'][0]['choice'],'')
        with self.client.get('/export') as response:
            self.assertEqual(response.data,self.path.read_bytes())

    def test_scoring(self):
        self.assertTrue(evaluate(self.path,report=self.report)[1].empty)
        for i,k in enumerate(['mixed','skipped','positive','neutral','negative']):
            self.assertEqual(self.save(i,k).status_code,200)
        progress,scores,details = evaluate(self.path,report=self.report)
        self.assertEqual(progress['judged'],3)
        self.assertEqual(progress['unseen'],995)
        self.assertEqual(len(scores),10)
        self.assertTrue((details.groupby('model').support.sum()==3).all())
        self.assertTrue(scores.macro_f1.notna().all())
        self.save(4,'mixed')
        self.assertTrue(evaluate(self.path,report=self.report)[1].macro_f1.isna().all())
