import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adapt_soundscapes import select_candidates, validate_weak, inventory, safe_audio_path, masked_bce

class TestAdaptation(unittest.TestCase):
    def test_selection_cap_and_determinism(self):
        c=[('a',0,(0,),.9),('a',1,(0,),.8),('b',0,(0,),.9),('c',0,(1,),.8),('d',0,(0,1),.9)]
        s=select_candidates(c,3,1,'balanced',42)
        self.assertEqual(s,select_candidates(c,3,1,'balanced',42));self.assertEqual(len({r[0] for r in s}),3)
        self.assertTrue(any(1 in r[2] for r in s));self.assertEqual(len(select_candidates(c,2,1,'random',42)),2)
    def test_unknown_mask(self):
        self.assertEqual(validate_weak([[1,0]],[[True,False]],[[.8,0]]).tolist(),[[True,False]])
        for y,k,w in [([[0,0]],[[True,False]],[[.8,0]]),([[1,0]],[[True,False]],[[.8,.1]]),([[1,0]],[[True,False]],[[float('nan'),0]])]:
            with self.assertRaises(ValueError):validate_weak(y,k,w)
    def test_inventory_and_safe_paths(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); (base/'labels').mkdir();pool=base/'unlabeled_soundscapes';pool.mkdir();(pool/'a.ogg').touch()
            np.savez_compressed(base/'labels'/'a.npz',relative='a.ogg',start_s=[0,5],target=[[1,0],[0,0]],known=[[1,0],[0,0]],weight=[[.9,0],[0,0]])
            _,c=inventory(base,['a','b']);self.assertEqual(len(c),1);self.assertEqual(c[0][:3],('a.ogg',0,(0,)))
            self.assertEqual(safe_audio_path(pool,'a.ogg'),pool/'a.ogg')
            with self.assertRaises(ValueError):safe_audio_path(pool,'../labels/a.npz')
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch is not installed in this environment')
    def test_masked_loss_gradients(self):
        import torch
        logits=torch.tensor([[0.,0.,0.]],requires_grad=True);targets=torch.tensor([[1.,0.,0.]]);weights=torch.tensor([[.8,0.,0.]])
        loss=masked_bce(logits,targets,weights);loss.backward()
        self.assertAlmostEqual(float(loss),.8*np.log(2),places=5);self.assertAlmostEqual(float(logits.grad[0,0]),-.4,places=6);self.assertEqual(logits.grad[0,1:].tolist(),[0.,0.])

if __name__=='__main__': unittest.main()
