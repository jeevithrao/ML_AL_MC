import json, tempfile, unittest, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from stage_candidate import safe_output,banner,read_f32,validate_provenance
from browser_candidate_smoke import classify_verdicts
class TestStaging(unittest.TestCase):
    def test_output_and_banner(self):
        with tempfile.TemporaryDirectory() as d:
            b=Path(d);docs=b/'docs';docs.mkdir()
            for out in [docs,docs/'model',b]:
                with self.assertRaises(ValueError):safe_output(docs,out)
            self.assertEqual(safe_output(docs,b/'stage')[1],b/'stage')
        self.assertIn('staging only',banner('<h1>Bird sound detector</h1>'))
        with self.assertRaises(ValueError):banner('<h1>Different</h1>')
    def test_fixtures(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'f.bin';np.array([1,2],dtype='<f4').tofile(p);self.assertEqual(read_f32(p,2).tolist(),[1,2]);self.assertRaises(ValueError,read_f32,p,3)
            np.array([1,np.nan],dtype='<f4').tofile(p);self.assertRaises(ValueError,read_f32,p,2)
    def test_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            b=Path(d);classes=[str(x) for x in range(182)]
            (b/'config.json').write_text(json.dumps({'classes':classes}));(b/'distillation_report.json').write_text(json.dumps({'candidate':'student_best.pt','candidate_sha256':'abc'}));e=b/'evaluation.json';e.write_text(json.dumps({'models':{'new_student':{'checkpoint_sha256':'abc','focal_test':{'macro_auc':.9}}}}))
            c,r=validate_provenance(b,e,'abc');self.assertEqual(c,classes);self.assertFalse(r['field_eval_present']);self.assertRaises(ValueError,validate_provenance,b,e,'other')
    def test_browser_verdict(self):
        self.assertTrue(classify_verdicts(['PASS']*4));self.assertFalse(classify_verdicts(['PASS']*3+['CHECK']));self.assertFalse(classify_verdicts(['PASS']*3))
if __name__=='__main__':unittest.main()
