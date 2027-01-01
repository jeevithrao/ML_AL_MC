import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soundscape_review import review_candidates
class TestReview(unittest.TestCase):
    def test_multilabel_silence_and_uncertainty(self):
        mask,u=review_candidates([[.95,.96,.02],[.99,.99,.99],[.5,.5,.5]], [.1,0,.1])
        self.assertEqual(mask.tolist(), [[True,True,False],[False,False,False],[False,False,False]])
        self.assertGreater(u[2],u[0]);self.assertEqual(u[1],-1)
if __name__=='__main__':unittest.main()
