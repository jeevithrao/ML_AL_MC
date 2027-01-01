import importlib.util
import json
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from distill_adapted import resolve_selection,kd_loss
from evaluate_candidates import masked_metrics,verified_labels

class TestCP5(unittest.TestCase):
    def test_masked_metrics(self):
        y=[[1,0],[0,0],[0,0]];p=[[.9,.99],[.1,.99],[.99,.01]];k=[[1,0],[1,0],[0,0]]
        r=masked_metrics(y,p,k,['a','b']);self.assertEqual(r['macro_auc'],1);self.assertEqual(r['scored_classes'],1);self.assertIsNone(r['per_class']['b']['auc']);self.assertEqual(r['known_labels'],2)
    def test_verified_labels_and_disjoint_recordings(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);sel=base/'selection.json';sel.write_text(json.dumps([{'recording':'a.ogg'}]));f=base/'labels.csv'
            header='recording,start_s,species,label,annotator\n';f.write_text(header+'b.ogg,0,a,1,expert\nb.ogg,5,a,0,expert\n')
            keys,y,k=verified_labels(f,['a','b'],[sel]);self.assertEqual(keys,[('b.ogg',0.),('b.ogg',5.)]);self.assertEqual(k.tolist(),[[True,False],[True,False]])
            f.write_text(header+'a.ogg,10,a,1,expert\n');self.assertRaises(ValueError,verified_labels,f,['a','b'],[sel])
    def test_selection_exact_species_and_windows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.npz';np.savez_compressed(p,start_s=[0,5],target=[[1,0],[0,1]],known=[[1,0],[0,1]],weight=[[.9,0],[0,.8]])
            self.assertEqual(resolve_selection([{'recording':'a.ogg','start_s':5,'species':['b']}],{'a.ogg':p},['a','b'])[0][:3],('a.ogg',1,(1,)))
            self.assertRaises(ValueError,resolve_selection,[{'recording':'a.ogg','start_s':5,'species':['a']}],{'a.ogg':p},['a','b'])
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch is not installed in this environment')
    def test_kd_detaches_teacher(self):
        import torch
        s=torch.zeros((1,2),requires_grad=True);t=torch.ones((1,2),requires_grad=True)
        loss=kd_loss(s,t,torch.tensor([[1.,0.]]));loss.backward();self.assertTrue(torch.isfinite(s.grad).all());self.assertIsNone(t.grad)
if __name__=='__main__':unittest.main()
