import unittest, tempfile, math, json
from fractions import Fraction as F
from pathlib import Path
from behavioral_widths import scalar_width,vector_width,verify_vector_witness
from behavioral_widths.quadratic import simplex_lower
from behavioral_widths.report import generate, load, digest
from behavioral_widths.workflow import verify_sources,expected_checkpoints,prepare,run_stage
ROOT=Path(__file__).resolve().parents[1]

class Core(unittest.TestCase):
    def test_scalar(self):
        self.assertEqual(scalar_width([[0],[1],[2]],[0,2,4],1),{'lower_rational':'1','upper_rational':'1'})
    def test_scalar_duplicate(self):self.assertEqual(scalar_width([[0],[0]],[0,2],100)['upper_rational'],'1')
    def test_scalar_irrational(self):
        w=scalar_width([[0,0],[1,1]],[0,2],1);a,b=map(F,[w['lower_rational'],w['upper_rational']]);self.assertLessEqual(b-a,F(1,10**15))
    def test_triangle(self):
        s=[[0],[0],[0]];y=[[0,0],[1,0],[.5,.8660254037844386]];w=vector_width(s,y,0);self.assertLess(w['upper']-w['lower'],1e-7);self.assertAlmostEqual(w['lower'],1/math.sqrt(3),places=7);verify_vector_witness(s,y,0,w)
    def test_single(self):
        w=vector_width([[1]],[[3,4]],1);self.assertEqual(w['upper'],0);verify_vector_witness([[1]],[[3,4]],1,w)
    def test_vector_nonzero(self):
        w=vector_width([[0],[1],[2]],[[0],[2],[4]],1);self.assertAlmostEqual(w['lower'],1);self.assertAlmostEqual(w['upper'],1)
    def test_tamper(self):
        w=vector_width([[0],[0]],[[0],[2]],0);w['upper_rational']='0';self.assertRaises(ValueError,verify_vector_witness,[[0],[0]],[[0],[2]],0,w)
    def test_negative(self):self.assertRaises(ValueError,scalar_width,[[0]],[1],-1)
    def test_simplex(self):self.assertEqual(simplex_lower([[2,1],[1,2]],['1/2','1/2'],0),F(3,2))
    def test_invalid_lambda(self):self.assertRaises(ValueError,simplex_lower,[[0,2],[2,0]],['1/2','1/2'],0)
    def test_source(self):self.assertEqual(verify_sources(ROOT)['manifest_counts'],{'63':36,'70':43})
    def test_checkpoints(self):
        p=list(expected_checkpoints(ROOT));self.assertEqual(sum(len(x[-1]) for x in p),25);self.assertTrue(all(x[2]['revision'] for x in p));self.assertEqual(digest(ROOT/'configs/llama_download_receipt.json'),p[0][-1]['mnsd_download.json'])
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            r=generate(ROOT,d);self.assertEqual(r['nested']['primary'],38);self.assertEqual(len(r['positive_contexts']),6);self.assertEqual(r['gram']['0.0']['topology_only'],66);self.assertEqual(r['behavior']['matched']['correct_prob']['sae_paired']['guided_larger'],60);self.assertEqual(r['optimization']['orders'],[323,324])
    def test_workspace(self):
        with tempfile.TemporaryDirectory() as d:
            w=prepare(ROOT,Path(d)/'work');self.assertTrue((w/'runs/v70_prospective_67/manifest.json').exists());self.assertRaises(ValueError,prepare,ROOT,w);(w/'mnsd_batch63.py').write_text('tampered');self.assertRaises(ValueError,run_stage,ROOT,w,'nested',True)

if __name__=='__main__':unittest.main()
