"""
Link2 (Gronchi, Bau', Maro' 2015, CMDA 123:105; review Gronchi 2021, arXiv:2111.02406).
Two attributables A_j=(alpha,delta,alphadot,deltadot) at epochs tbar_j, heliocentric observer state (q_j, qdot_j).
Unknowns (rho1, rho2, rhodot1, rhodot2).  System:  c1 = c2  and  xi = (K1-K2) x (r1-r2) = 0,
  K = 1/2 |rdot|^2 r - (rdot.r) rdot   (mu does not appear).
Elimination exactly as in Sect. 5 of the paper:
  q(rho1,rho2) = J.(D1xD2) = 0  (conic, no cross term),  rhodot_j = quadratic polynomials in (rho1,rho2),
  p_j = xi.e_j^rho (j=1,2), reduce modulo q, v_j = resultant-like univariate degree-10 polynomials in rho2,
  common roots of v1,v2 (degree-9 gcd) found by high-precision root matching (mpmath, 60 digits),
  rho1 = -a0~/a1~ at each root.  The two spurious roots (points P1,P2) are the unmatched ones.
"""
import numpy as np
import mpmath as mp
mp.mp.dps = 60

def padd(a, b, s=1):
    r = dict(a)
    for k, v in b.items(): r[k] = r.get(k, 0) + s*v
    return r
def pmul(a, b):
    r = {}
    for (i, j), v in a.items():
        for (k, l), w in b.items():
            key = (i+k, j+l); r[key] = r.get(key, 0) + v*w
    return r
def pscale(a, s): return {k: v*s for k, v in a.items()}
def pc(c): return {(0, 0): mp.mpf(c)}
def vadd(a, b, s=1): return [padd(a[i], b[i], s) for i in range(3)]
def vdot(a, b):
    r = {}
    for i in range(3): r = padd(r, pmul(a[i], b[i]))
    return r
def vcross(a, b):
    return [padd(pmul(a[1], b[2]), pmul(a[2], b[1]), -1), padd(pmul(a[2], b[0]), pmul(a[0], b[2]), -1),
            padd(pmul(a[0], b[1]), pmul(a[1], b[0]), -1)]
def vconst(x): return [pc(float(x[i])) for i in range(3)]
def peval(p, x1, x2):
    s = mp.mpf(0)
    for (i, j), v in p.items(): s += v*x1**i*x2**j
    return s
def prune(p, rel=1e-40):
    m = max([abs(v) for v in p.values()] + [mp.mpf(0)])
    return {k: v for k, v in p.items() if abs(v) > rel*m} if m > 0 else {}

def attr_vectors(q, qd, att):
    a, d, ad, dd = att
    ca, sa, cd, sd = np.cos(a), np.sin(a), np.cos(d), np.sin(d)
    u = np.array([cd*ca, cd*sa, sd])
    du = np.array([-sd*ca*dd - cd*sa*ad, -sd*sa*dd + cd*ca*ad, cd*dd])   # = alphadot cos(delta) e_alpha + deltadot e_delta
    return u, du

def link2(q1, qd1, att1, q2, qd2, att2, return_poly=False):
    """returns list of dict(rho1,rho2,rhod1,rhod2) for real roots (any sign) plus diagnostics."""
    u1, du1 = attr_vectors(q1, qd1, att1); u2, du2 = attr_vectors(q2, qd2, att2)
    M = lambda x: [mp.mpf(float(t)) for t in x]
    q1m, qd1m, u1m, du1m, q2m, qd2m, u2m, du2m = map(M, (q1, qd1, u1, du1, q2, qd2, u2, du2))
    cr = lambda a, b: [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    dt = lambda a, b: sum(x*y for x, y in zip(a, b))
    D1, D2 = cr(q1m, u1m), cr(q2m, u2m)
    E1, E2 = cr(u1m, du1m), cr(u2m, du2m)
    F1 = [x+y for x, y in zip(cr(q1m, du1m), cr(u1m, qd1m))]; F2 = [x+y for x, y in zip(cr(q2m, du2m), cr(u2m, qd2m))]
    G1, G2 = cr(q1m, qd1m), cr(q2m, qd2m)
    W = cr(D1, D2); W2 = dt(W, W)
    R1, R2 = {(1, 0): mp.mpf(1)}, {(0, 1): mp.mpf(1)}
    R1s, R2s = pmul(R1, R1), pmul(R2, R2)
    J = []
    for k in range(3):
        t = pscale(R2s, E2[k]); t = padd(t, R1s, -E1[k]); t = padd(t, pscale(R2, F2[k])); t = padd(t, pscale(R1, F1[k]), -1)
        t = padd(t, pc(G2[k]-G1[k])); J.append(t)
    qpoly = prune(vdot(J, [pc(w) for w in W]))
    # rhodot polynomials
    JxD2 = vcross(J, [pc(x) for x in D2]); JxD1 = vcross(J, [pc(x) for x in D1])
    rd1 = pscale(vdot(JxD2, [pc(w) for w in W]), 1/W2); rd2 = pscale(vdot(JxD1, [pc(w) for w in W]), 1/W2)
    # states as polynomial vectors
    r1 = [padd(pc(q1m[k]), pscale(R1, u1m[k])) for k in range(3)]; r2 = [padd(pc(q2m[k]), pscale(R2, u2m[k])) for k in range(3)]
    v1 = [padd(padd(pc(qd1m[k]), pscale(rd1, u1m[k])), pscale(R1, du1m[k])) for k in range(3)]
    v2 = [padd(padd(pc(qd2m[k]), pscale(rd2, u2m[k])), pscale(R2, du2m[k])) for k in range(3)]
    def Kf(r, v):
        vv = vdot(v, v); rv = vdot(r, v)
        return [padd(pscale(pmul(vv, r[k]), mp.mpf(1)/2), pmul(rv, v[k]), -1) for k in range(3)]
    K1, K2 = Kf(r1, v1), Kf(r2, v2)
    dK = vadd(K1, K2, -1); dr = vadd(r1, r2, -1)
    xi = vcross(dK, dr)
    p1 = prune(vdot(xi, [pc(x) for x in u1m])); p2 = prune(vdot(xi, [pc(x) for x in u2m]))
    b2, b1 = qpoly.get((2, 0), mp.mpf(0)), qpoly.get((1, 0), mp.mpf(0))
    if abs(b2) < mp.mpf(10)**-40: return [], dict(err='q20=0')
    b0 = {(0, j): qpoly.get((0, j), mp.mpf(0)) for j in range(3)}
    cross = abs(qpoly.get((1, 1), mp.mpf(0)))
    # beta_h, gamma_h  (rho1^h = beta_h rho1 + gamma_h)
    beta = {2: pc(-b1/b2)}; gamma = {2: pscale(b0, -1/b2)}
    for h in range(2, 9):
        beta[h+1] = padd(pmul(beta[h], beta[2]), gamma[h]); gamma[h+1] = pmul(beta[h], gamma[2])
    def reduce(p):
        deg = max(i for (i, j) in p) if p else 0
        a = {h: {(0, j): v for (i, j), v in p.items() if i == h} for h in range(deg+1)}
        t1 = a.get(1, {}); t0 = a.get(0, {})
        for h in range(2, deg+1):
            t1 = padd(t1, pmul(a[h], beta[h])); t0 = padd(t0, pmul(a[h], gamma[h]))
        return prune(t1), prune(t0)
    A11, A10 = reduce(p1); A21, A20 = reduce(p2)
    def vpoly(A1_, A0_):
        t = pscale(pmul(A0_, A0_), b2); t = padd(t, pscale(pmul(A0_, A1_), b1), -1); t = padd(t, pmul(b0, pmul(A1_, A1_)))
        return prune(t)
    V1, V2 = vpoly(A11, A10), vpoly(A21, A20)
    def coeffs(p):
        if not p: return []
        n = max(j for (i, j) in p); c = [p.get((0, j), mp.mpf(0)) for j in range(n, -1, -1)]
        m = max(abs(x) for x in c)
        while c and abs(c[0]) < mp.mpf(10)**-40*m: c = c[1:]
        return c
    c1, c2 = coeffs(V1), coeffs(V2)
    if len(c1) < 2 or len(c2) < 2: return [], dict(err='degenerate v')
    z1 = mp.polyroots(c1, maxsteps=2000, extraprec=600, error=False); z2 = mp.polyroots(c2, maxsteps=2000, extraprec=600, error=False)
    sols = []; used = set(); diag = dict(deg1=len(c1)-1, deg2=len(c2)-1, qcross=float(cross), matched=0)
    for a in z1:
        dmin, jm = None, None
        for j, b in enumerate(z2):
            if j in used: continue
            dd = abs(a-b)
            if dmin is None or dd < dmin: dmin, jm = dd, j
        if jm is None or dmin > mp.mpf(10)**-8*(1+abs(a)): continue
        used.add(jm); diag['matched'] += 1
        z = (a+z2[jm])/2
        if abs(mp.im(z)) > mp.mpf(10)**-9*(1+abs(z)): continue
        x2 = mp.re(z)
        a1 = peval(A11, 0, x2); a0 = peval(A10, 0, x2)
        a1b = peval(A21, 0, x2); a0b = peval(A20, 0, x2)
        if abs(a1) >= abs(a1b) and abs(a1) > mp.mpf(10)**-40: x1 = -a0/a1
        elif abs(a1b) > mp.mpf(10)**-40: x1 = -a0b/a1b
        else: continue
        sols.append(dict(rho1=float(x1), rho2=float(x2), rhod1=float(peval(rd1, x1, x2)), rhod2=float(peval(rd2, x1, x2)),
                         res=float(max(abs(peval(qpoly, x1, x2)), abs(peval(p1, x1, x2)), abs(peval(p2, x1, x2))))))
    return sols, diag

# ------------------------------------------------------------------ synthetic validation
if __name__ == '__main__':
    import bench as B
    from bench_kint import kepler
    MU = B.GM_S
    n = 2*np.pi/365.256
    def obs_state(t): return np.array([np.cos(n*t), np.sin(n*t), 0.0]), n*np.array([-np.sin(n*t), np.cos(n*t), 0.0])
    def attrib(r, v, q, qd):
        d = r-q; dd = v-qd; rho = np.linalg.norm(d); u = d/rho; ud = (dd-(dd@u)*u)/rho
        a = np.arctan2(u[1], u[0]); de = np.arcsin(u[2])
        ad = (u[0]*ud[1]-u[1]*ud[0])/(u[0]**2+u[1]**2); dd_ = ud[2]/np.cos(de)
        return np.array([a, de, ad, dd_]), rho, u@dd
    import time
    for case, (r0, v0, t1, t2) in enumerate([
            (np.array([1.3, 0.2, 0.15]), np.array([-0.004, 0.012, 0.002]), 0.0, 7.0),
            (np.array([0.9, -0.5, 0.1]), np.array([0.008, 0.010, -0.002]), 3.0, 20.0),
            (np.array([-1.1, 0.6, 0.3]), np.array([-0.006, -0.011, 0.001]), 0.0, 3.0)]):
        out = []
        for t in (t1, t2):
            r, v = kepler(r0, v0, t); q, qd = obs_state(t); out.append((attrib(r, v, q, qd)[0], q, qd, r, v))
        (A1, q1, qd1, r1, v1), (A2, q2, qd2, r2, v2) = out
        rho1, rd1 = A1[0:0] if False else (np.linalg.norm(r1-q1), (r1-q1)@(v1-qd1)/np.linalg.norm(r1-q1)); rho2 = np.linalg.norm(r2-q2)
        t0 = time.time(); sols, diag = link2(q1, qd1, A1, q2, qd2, A2)
        best = min(sols, key=lambda s: abs(s['rho2']-rho2)/rho2 + abs(s['rho1']-rho1)/rho1)
        print(f"case {case}: truth rho1={rho1:.8f} rho2={rho2:.8f}; diag={diag}; nroots_real={len(sols)}; time={time.time()-t0:.2f}s")
        print(f"   nearest root rho1={best['rho1']:.8f} rho2={best['rho2']:.8f} rhod1={best['rhod1']:.3e} (true {rd1:.3e}) res={best['res']:.1e}")
        print("   roots(rho1,rho2):", [(round(s['rho1'], 4), round(s['rho2'], 4)) for s in sols])
