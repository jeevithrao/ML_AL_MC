import csv, tempfile, unittest, sys, json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from birdnet_consensus import align, weak_labels, taxonomy, recording_id, load_detections, run

class TestConsensus(unittest.TestCase):
    def test_alignment_and_unknowns(self):
        b=align([0,5,10],[(3,6,'a',.95),(6,9,'b',.91)],['a','b'])
        self.assertTrue(np.isnan(b[1,0]));self.assertAlmostEqual(float(b[0,0]),.95,places=6)
        self.assertAlmostEqual(float(b[1,1]),.91,places=6);self.assertTrue(np.isnan(b[2]).all())
        mask,w,_,_=weak_labels([[.9,.9],[.9,.9],[.99,.99]],b,[.1,.1,.1])
        self.assertEqual(mask.tolist(),[[True,False],[False,True],[False,False]])
        self.assertEqual(float(w[0,1]),0.)
    def test_silence_and_no_forced_negative(self):
        m,w,_,_=weak_labels([[.95,.1],[.95,.1]],[[.9,.95],[.9,.95]],[0,.1])
        self.assertEqual(m.tolist(),[[False,False],[True,False]])
        self.assertEqual(w[1,1],0.)
    def test_strict_taxonomy_and_recording_path(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'meta.csv';p.write_text('primary_label,scientific_name\na,Species one\nb,Species two\nb,Species one\n')
            m,amb=taxonomy(p,['a','b']);self.assertEqual(m,{'species two':'b'});self.assertEqual(amb,{'species one':['a','b']})
        self.assertEqual(recording_id('/data/unlabeled_soundscapes/sub/a.ogg','/data/unlabeled_soundscapes'),'sub/a.ogg')
        self.assertIsNone(recording_id('/data/test_soundscapes/a.ogg','/data/unlabeled_soundscapes'))
        self.assertIsNone(recording_id('../test_soundscapes/a.ogg','/data/unlabeled_soundscapes'))
    def test_end_to_end_masks_and_abstentions(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);cache=base/'cache';(cache/'predictions').mkdir(parents=True)
            (cache/'manifest.json').write_text(json.dumps({'classes':['a','b'],'pool_root':'/data/unlabeled_soundscapes'}))
            np.savez_compressed(cache/'predictions'/'x.npz',relative='x.ogg',start_s=[0,5],rms=[.1,.1],probabilities=[[.9,.1],[.9,.1]])
            meta=base/'metadata.csv';meta.write_text('primary_label,scientific_name\na,Species one\nb,Species two\n')
            pred=base/'birdnet.csv';pred.write_text('Start (s),End (s),Scientific name,Confidence,File\n0,3,Species one,0.95,/data/unlabeled_soundscapes/x.ogg\n5,8,Species two,0.95,/data/unlabeled_soundscapes/x.ogg\n')
            out=base/'out';run(SimpleNamespace(cache=cache,out=out,metadata=meta,birdnet_csv=pred,min_overlap=1.5,teacher_threshold=.8,birdnet_threshold=.8,silence_rms=.0001))
            report=json.loads((out/'consensus_report.json').read_text());self.assertEqual(report['window_status'],{'consensus_weak_positive':1,'disagreement_review':1})
            with np.load(out/'labels'/'x.npz') as z:self.assertEqual(z['known'].tolist(),[[True,False],[False,False]])
if __name__=='__main__': unittest.main()
