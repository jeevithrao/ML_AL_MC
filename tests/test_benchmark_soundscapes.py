from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from benchmark_soundscapes import sample_paths, estimate

class TestBenchmark(unittest.TestCase):
    def test_seeded_sample(self):
        f=list(range(100))
        self.assertEqual(sample_paths(f,10,42),sample_paths(f,10,42))
        self.assertEqual(len(set(sample_paths(f,10,42))),10)
        self.assertEqual(sample_paths(f,200,42),f)
    def test_window_projection(self):
        r=estimate(480,60,405120,10,8440,1<<20)
        self.assertEqual(r['windows_per_second'],8)
        self.assertAlmostEqual(r['estimated_full_pool_hours'],14.0666666667)
        self.assertAlmostEqual(r['estimated_cache_gib'],844/1024)
        with self.assertRaises(ValueError): estimate(0,60,100,10,100,1)
if __name__=='__main__': unittest.main()
