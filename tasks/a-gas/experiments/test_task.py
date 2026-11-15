import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from baselines.model import Model
from baselines.data import read_dataset
import numpy as np
import adapter
PACK=HERE.parents[1]/'竞赛训练包/cpu-a-guide-20261110-v1'

class TaskTests(unittest.TestCase):
    def test_noise_resume_and_inference(self):
        a=Model.load(PACK/'checkpoint.npz'); b=Model.load(PACK/'checkpoint.npz')
        data=read_dataset(PACK/'public/train.jsonl','classification',a.meta['classes'])
        expected=a.predict(data['x'])
        a.meta['input_noise']=b.meta['input_noise']=.6
        a.meta['sampling']=b.meta['sampling']='balanced'
        np.testing.assert_array_equal(expected,a.predict(data['x']))
        a.fit(data['x'],data['y'],4);b.fit(data['x'],data['y'],2)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'checkpoint.npz';b.save(p);b=Model.load(p);b.fit(data['x'],data['y'],2)
        for k in a.params:np.testing.assert_array_equal(a.params[k],b.params[k])
        np.testing.assert_array_equal(a.first['w1'],b.first['w1'])
        np.testing.assert_array_equal(a.mean,Model.load(PACK/'checkpoint.npz').mean)

    def test_noise_validation(self):
        for value in [-1,float('nan'),float('inf'),True,4]:
            m=Model.load(PACK/'checkpoint.npz');m.meta['input_noise']=value
            with self.assertRaises(ValueError):m.validate()

    def test_balanced_resume_equivalence(self):
        a=Model.load(PACK/'checkpoint.npz'); b=Model.load(PACK/'checkpoint.npz')
        data=read_dataset(PACK/'public/train.jsonl','classification',a.meta['classes'])
        a.meta['sampling']=b.meta['sampling']='balanced'
        a.fit(data['x'],data['y'],4);b.fit(data['x'],data['y'],2)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'checkpoint.npz'; b.save(p);b=Model.load(p);b.fit(data['x'],data['y'],2)
        for k in a.params:np.testing.assert_array_equal(a.params[k],b.params[k])

    def test_adapter_train_predict_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=adapter.train(str(PACK/'checkpoint.npz'),{'train':str(PACK/'public/train.jsonl'), 'validation':str(PACK/'public/validation.jsonl')},
                {'output_dir':str(Path(tmp)/'round'),'epochs':2,'sampling':'balanced','batch_size':64,'input_noise':.6})
            old=Model.load(PACK/'checkpoint.npz');new=Model.load(result['checkpoint'])
            self.assertGreater(new.meta['steps'],old.meta['steps'])
            self.assertEqual(new.meta['input_noise'],.6)
            np.testing.assert_array_equal(old.mean,new.mean);np.testing.assert_array_equal(old.scale,new.scale)
            self.assertEqual(adapter.rollback(result['checkpoint']),str((PACK/'checkpoint.npz').resolve()))
            data=read_dataset(PACK/'public/validation.jsonl','classification',old.meta['classes'])
            prediction=adapter.predict(result['checkpoint'],{'features':data['x'][0].tolist()})
            self.assertEqual(len(prediction['outputs']),6)
            self.assertAlmostEqual(sum(p['score'] for p in prediction['outputs']),1)
            self.assertEqual(adapter.evaluate(result['checkpoint'],PACK/'public/validation.jsonl')['rows'],1244)
            with self.assertRaises(FileExistsError):
                adapter.train(result['checkpoint'],{}, {'output_dir':result['output_dir']})

if __name__=='__main__':unittest.main()
