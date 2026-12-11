import unittest, math
from fractions import Fraction as F
import numpy as np
from mnsd_socp_pilot import solve, exact_bounds, norm_up, centered, edges
class Tests(unittest.TestCase):
 def test_triangle(self):
  y=[[F(0),F(0)],[F(1),F(0)],[F(1,2),F(8660254037844386,10**16)]]
  a=solve(y,[F(0)]*3,[F(0)]*3)
  self.assertLess(a['upper']-a['lower'],1e-7);self.assertAlmostEqual(a['lower'],1/math.sqrt(3),places=7)
 def test_nonzero_radius(self):
  y=[[F(0)],[F(2)],[F(4)]];c=[F(1),F(2),F(1)];a=solve(y,c,c)
  self.assertLessEqual(a['lower'],1.);self.assertGreaterEqual(a['upper'],1.);self.assertLess(a['upper']-a['lower'],1e-7)
 def test_distance_uncertainty(self):
  y=[[F(0)],[F(2)]];a=solve(y,[F(1)],[F(3,2)])
  self.assertLessEqual(a['lower'],.25);self.assertGreaterEqual(a['upper'],.5);self.assertGreater(a['lower'],.249999)
 def test_repair_zero_edge(self):
  y=[[F(0)],[F(1)],[F(2)]];lo=[F(0),F(1),F(1)];l,u,s=exact_bounds(y,lo,lo,y,[[F(0)]]*3);self.assertEqual(l,0);self.assertGreaterEqual(u,F(1,2))
 def test_false_dual(self):
  y=[[F(0)],[F(2)]];l,u,s=exact_bounds(y,[F(1)],[F(1)],[[F(0)],[F(100)]],[[F(400)]])
  self.assertEqual(l,0);self.assertGreaterEqual(u,F(1,2))
 def test_norm(self):
  for v in [[F(1),F(1)],[F(1,10**20)],[F(0)]]:self.assertGreaterEqual(norm_up(v)**2,sum(x*x for x in v))
 def test_centered(self):
  y=centered([[0.,1.,2.,3.],[5.,4.,3.,2.]]);self.assertEqual(y[0],[0]*4);self.assertEqual(sum(y[1]),0)
 def test_exact_label(self):
  y=[[F(0),F(0)],[F(3),F(4)]];a=solve(y,[F(5)],[F(5)]);self.assertLess(a['upper'],1e-12)
if __name__=='__main__':unittest.main()
