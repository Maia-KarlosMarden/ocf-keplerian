"""Link2 sanity tests (pytest, or `python test_link2.py`): noise-free synthetic orbits must be recovered exactly among the roots."""
import numpy as np
import bench as B
from bench_kint import kepler
from link2 import link2

def _case(r0, v0, t1, t2):
    n = 2*np.pi/365.256
    obs = lambda t: (np.array([np.cos(n*t), np.sin(n*t), 0.0]), n*np.array([-np.sin(n*t), np.cos(n*t), 0.0]))
    out = []
    for t in (t1, t2):
        r, v = kepler(r0, v0, t); q, qd = obs(t); d = r-q; dd = v-qd; rho = np.linalg.norm(d); u = d/rho; ud = (dd-(dd@u)*u)/rho
        a = np.arctan2(u[1], u[0]); de = np.arcsin(u[2]); ad = (u[0]*ud[1]-u[1]*ud[0])/(u[0]**2+u[1]**2)
        out.append((np.array([a, de, ad, ud[2]/np.cos(de)]), q, qd, rho))
    return out

def test_recovers_truth():
    for r0, v0, t1, t2 in [([1.3, .2, .15], [-.004, .012, .002], 0, 7), ([.9, -.5, .1], [.008, .01, -.002], 3, 20), ([-1.1, .6, .3], [-.006, -.011, .001], 0, 3)]:
        (A1, q1, qd1, rho1), (A2, q2, qd2, rho2) = _case(np.array(r0), np.array(v0), t1, t2)
        sols, diag = link2(q1, qd1, A1, q2, qd2, A2)
        assert diag['matched'] == 9
        best = min(sols, key=lambda s: abs(s['rho1']-rho1)+abs(s['rho2']-rho2))
        assert abs(best['rho1']-rho1) < 1e-9 and abs(best['rho2']-rho2) < 1e-9

if __name__ == '__main__':
    test_recovers_truth(); print('Link2 synthetic recovery: OK')
