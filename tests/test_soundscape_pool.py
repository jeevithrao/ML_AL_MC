import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from soundscape_pool import discover, run_pool, cache_path

class TestPool(unittest.TestCase):
    def test_resume_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'unlabeled_soundscapes'; root.mkdir()
            for name in ('a.ogg', 'b.ogg'): (root/name).write_bytes(b'fake')
            root, files = discover(root); out = Path(d)/'out'; calls=[]
            def score(path):
                calls.append(path.name)
                if path.name == 'b.ogg': raise ValueError('bad audio')
                return [0,5], [.1,.2], [[.8,.1],[.3,.4]]
            r = run_pool(root, files, out, ['x','y'], 'v1', score)
            self.assertEqual((r['completed'],r['cached'],r['windows'],len(r['failed'])),(1,0,2,1))
            with np.load(cache_path(out,'a.ogg')) as z: self.assertEqual(z['probabilities'].shape,(2,2))
            r = run_pool(root, files, out, ['x','y'], 'v1', score)
            self.assertEqual(calls,['a.ogg','b.ogg','b.ogg'])
            self.assertEqual(r['cached'],1)
            with self.assertRaises(ValueError): run_pool(root,files,out,['x','y'],'v2',score)
    def test_test_data_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'test_soundscapes'; root.mkdir()
            with self.assertRaises(ValueError): discover(root)

if __name__ == '__main__': unittest.main()
