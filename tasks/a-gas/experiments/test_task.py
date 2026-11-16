import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
os.environ['BASELINE_CPU_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from baselines.model import Model
from baselines.data import read_dataset
from baselines.pair_head import fit_pair_head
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

    def test_pair_head_checkpoint_and_adapter(self):
        model=Model.load(PACK/'checkpoint.npz')
        train=read_dataset(PACK/'public/train.jsonl','classification',model.meta['classes'])
        validation=read_dataset(PACK/'public/validation.jsonl','classification',model.meta['classes'],model.meta['paths'])
        original=model.predict(validation['x'][:10])
        model.meta['pair_head']=fit_pair_head(train['x'],train['y'],model.meta['classes'])
        corrected=model.predict(validation['x'][:10])
        np.testing.assert_array_equal(original[:,[1,2,4,5]],corrected[:,[1,2,4,5]])
        np.testing.assert_allclose(corrected.sum(axis=1),1,rtol=0,atol=1e-14)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'checkpoint.npz';model.save(checkpoint)
            loaded=Model.load(checkpoint)
            np.testing.assert_array_equal(corrected,loaded.predict(validation['x'][:10]))
            answer=adapter.predict(str(checkpoint),{'features':validation['x'][0].tolist()})
            self.assertAlmostEqual(sum(item['score'] for item in answer['outputs']),1)
            self.assertEqual(adapter.evaluate(str(checkpoint),PACK/'public/validation.jsonl')['rows'],1244)
            continued=adapter.train(str(checkpoint),{'train':str(PACK/'public/train.jsonl'),
                'validation':str(PACK/'public/validation.jsonl')},{'output_dir':str(Path(tmp)/'continued'),'epochs':1})
            self.assertEqual(Model.load(continued['checkpoint']).meta['pair_head'],model.meta['pair_head'])
            self.assertEqual(adapter.rollback(continued['checkpoint']),str(checkpoint.resolve()))

    def test_pair_head_rejects_corrupted_metadata(self):
        model=Model.load(PACK/'checkpoint.npz')
        train=read_dataset(PACK/'public/train.jsonl','classification',model.meta['classes'])
        model.meta['pair_head']=fit_pair_head(train['x'],train['y'],model.meta['classes'])
        model.meta['pair_head']['coefficients'][0]=float('nan')
        with self.assertRaises(ValueError):model.validate()

    def test_adapter_can_fit_pair_head_from_official_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=adapter.train(str(PACK/'checkpoint.npz'),{'train':str(PACK/'public/train.jsonl'),
                'validation':str(PACK/'public/validation.jsonl')},
                {'output_dir':str(Path(tmp)/'round'),'epochs':1,'pair_head':True})
            model=Model.load(result['checkpoint'])
            self.assertEqual(model.meta['pair_head']['source_counts'],[90,30])
            self.assertEqual(adapter.rollback(result['checkpoint']),str((PACK/'checkpoint.npz').resolve()))
            score=adapter.evaluate(result['checkpoint'],PACK/'public/validation.jsonl')['metrics']['macro_f1']
            self.assertGreater(score,.8)

    def test_pair_head_from_plain_continuation_and_again(self):
        batch={'train':str(PACK/'public/train.jsonl'),
               'validation':str(PACK/'public/validation.jsonl')}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ordinary=adapter.train(str(PACK/'checkpoint.npz'),batch,
                                   {'output_dir':str(root/'ordinary'),'epochs':1})
            first=adapter.train(ordinary['checkpoint'],batch,
                                {'output_dir':str(root/'pair_first'),'epochs':1,'pair_head':True})
            first_model=Model.load(first['checkpoint'])
            self.assertEqual(first_model.meta['pair_head']['source_counts'],[90,30])
            ordinary_score=adapter.evaluate(ordinary['checkpoint'],batch['validation'])['metrics']['macro_f1']
            first_score=adapter.evaluate(first['checkpoint'],batch['validation'])['metrics']['macro_f1']
            self.assertGreater(first_score,ordinary_score+.005)
            second=adapter.train(first['checkpoint'],batch,
                                 {'output_dir':str(root/'pair_again'),'epochs':1,'pair_head':True})
            second_model=Model.load(second['checkpoint'])
            self.assertEqual(second_model.meta['pair_head'],first_model.meta['pair_head'])
            second_score=adapter.evaluate(second['checkpoint'],batch['validation'])['metrics']['macro_f1']
            self.assertGreaterEqual(second_score,first_score-.02)
            self.assertEqual(adapter.rollback(second['checkpoint']),str(Path(first['checkpoint']).resolve()))
            validation=read_dataset(batch['validation'],'classification',second_model.meta['classes'],second_model.meta['paths'])
            answer=adapter.predict(second['checkpoint'],{'features':validation['x'][0].tolist()})
            self.assertAlmostEqual(sum(item['score'] for item in answer['outputs']),1)

if __name__=='__main__':unittest.main()
