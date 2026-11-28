"""
K8: does a cheap relational (OCF-A / OCF-LOS V3) screen on the gravity-only fit flag NEAs with real non-gravitational
(transverse) acceleration, with the right sign, without fitting A2?  Compared with the standard Delta-chi2 detector.
Known field: DE421 Sun, planets, Moon + Sun 1PN + Ceres, Pallas, Vesta (integrated from JPL elements).
Data: accepted ground-based optical obs from 1995 on, <= 60 per apparition (uniform thinning).
"""
import json, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
import bench as B

AU_KM = B.AU_KM; DAY = 86400.0
JD0, JD1 = 2449353.5, 2461420.0           # 1994-01-01 .. 2027-01
ART = json.load(open('asteroids.json'))
AST = ['ceres', 'pallas', 'vesta']
GM_AST = np.array([ART[a]['GM_km3s2']*DAY**2/AU_KM**3 for a in AST])

class Eph13:
    def __init__(self, base):
        self.b = base
        g = np.arange(JD0, JD1+0.125, 0.125); rows = []
        rhs = B.rhs_factory(base)
        for a in AST:
            el = ART[a]['el']; r, v = B.kep2cart(B.GM_S, el[2], el[1], *np.radians(el[3:7]))
            y = np.concatenate([r+base.p(el[0])[0], v+base.v(el[0])[0]])
            sb = solve_ivp(rhs, (el[0], JD0-1), y, method='DOP853', rtol=1e-11, atol=1e-15, dense_output=True)
            sf = solve_ivp(rhs, (el[0], JD1+1), y, method='DOP853', rtol=1e-11, atol=1e-15, dense_output=True)
            rows.append(np.where((g < el[0])[:, None], sb.sol(np.minimum(g, el[0])).T[:, :3], sf.sol(np.maximum(g, el[0])).T[:, :3]))
        self.a = CubicSpline(g, np.stack(rows, 1), axis=0)
    def p(self, t): return np.vstack([self.b.p(t), self.a(t)])
    def v(self, t): return np.vstack([self.b.v(t), self.a(t, 1)])

def setup():
    base = B.Eph(JD0-5, JD1+5)
    E = Eph13(base)
    B.GMS = np.concatenate([B.GMS[:10], GM_AST])
    return E

def rhs_ng(E, A2):
    base = B.rhs_factory(E)
    def rhs(t, y):
        d = base(t, y)
        if A2 != 0.0:
            P = E.p(t); r = y[:3]-P[0]; vr = y[3:]-E.v(t)[0]; rn = np.linalg.norm(r)
            h = np.cross(r, vr); th = np.cross(h/np.linalg.norm(h), r/rn)
            d[3:] += A2*th/rn**2
        return d
    return rhs

def propagate(E, y0, T0, times, A2=0.0, rtol=1e-10, dense=False):
    times = np.asarray(times, float); ut, inv = np.unique(times, return_inverse=True)
    rhs = rhs_ng(E, A2); out = np.empty((len(ut), 6)); sols = []
    for sgn in (-1, 1):
        m = ut < T0 if sgn < 0 else ut >= T0
        if not m.any(): continue
        te = ut[m][::-1] if sgn < 0 else ut[m]
        s = solve_ivp(rhs, (T0, te[-1]), y0, method='DOP853', rtol=rtol, atol=1e-15, t_eval=te, dense_output=dense)
        if s.status != 0: raise RuntimeError('integration')
        out[m] = s.y.T[::-1] if sgn < 0 else s.y.T
        sols.append((min(T0, te[-1]), max(T0, te[-1]), s.sol))
    X = out[inv]
    if not dense: return X
    def st(t):
        t = np.atleast_1d(t); o = np.empty((len(t), 6))
        for lo, hi, f in sols:
            mm = (t >= lo-1e-9) & (t <= hi+1e-9)
            if mm.any(): o[mm] = f(t[mm]).T
        return o
    return X, st

def resid(E, p, T0, obs, use_A2):
    y0 = p[:6]; A2 = p[6] if use_A2 else 0.0
    jds = np.array([o['jd'] for o in obs]); n = len(jds)
    X = propagate(E, y0, T0, np.concatenate([jds, jds-0.01]), A2)
    out = np.empty(2*n)
    for k, o in enumerate(obs):
        ob = E.p(o['jd'])[3]+o['site']; x1, x0 = X[k, :3], X[n+k, :3]; tau = np.linalg.norm(x1-ob)/B.C_AUD
        for _ in range(2):
            x = x1+(x0-x1)*(tau/0.01); rho = x-ob; tau = np.linalg.norm(rho)/B.C_AUD
        out[2*k:2*k+2] = B.resid_one(o, rho)
    return out

STEPS = np.array([1e-8]*3 + [1e-10]*3 + [1e-13])
def jac(E, p, T0, obs, cols, use_A2):
    J = np.zeros((2*len(obs), len(p)))
    for k in cols:
        d = np.zeros(len(p)); d[k] = STEPS[k]
        J[:, k] = -(resid(E, p+d, T0, obs, use_A2)-resid(E, p-d, T0, obs, use_A2))/(2*STEPS[k])
    return J

def gauss_newton(E, p, T0, obs, w, J, use_A2, iters=12):
    r = resid(E, p, T0, obs, use_A2); chi = float((w*r*r).sum()); nev = 1
    for _ in range(iters):
        N = J.T@(w[:, None]*J); dx = np.linalg.solve(N, J.T@(w*r)); lam = 1.0
        while True:
            pn = p+lam*dx; rn = resid(E, pn, T0, obs, use_A2); nev += 1; cn = float((w*rn*rn).sum())
            if cn <= chi or lam < 0.02: break
            lam *= 0.3
        improved = chi - cn
        if cn <= chi: p, r, chi = pn, rn, cn
        if improved < 1e-3*max(1.0, chi): break
    return p, chi, r, np.linalg.inv(J.T@(w[:, None]*J)), nev

def screen(E, y, T0, obs):
    """OCF-LOS V3 relational residuals on the gravity-only solution: signed normalised d1 (shape), d2 (timing)."""
    jd = np.array([o['jd'] for o in obs]); O = np.array([E.p(o['jd'])[3]+o['site'] for o in obs])
    _, st = propagate(E, y, T0, [jd.min()-0.05, jd.max()+0.01], dense=True)
    def D(u):
        S = np.array([E.p(t)[0] for t in jd])
        X0 = st(jd)
        out1, out2 = np.empty(len(jd)), np.empty(len(jd))
        for k in range(len(jd)):
            Sk = E.p(jd[k])[0]; rX, vX = X0[k, :3]-Sk, X0[k, 3:]-E.v(jd[k])[0]
            n_, p_, e_ = B.invariants(rX, vX)
            den = n_@u[k]; rho = -n_@(O[k]-Sk)/den; tr = jd[k]-abs(rho)/B.C_AUD
            X = st(np.array([tr]))[0]; Sr = E.p(tr)[0]
            n_, p_, e_ = B.invariants(X[:3]-Sr, X[3:]-E.v(tr)[0])
            den = n_@u[k]; rho = -n_@(O[k]-Sr)/den; r = O[k]-Sr+rho*u[k]; rn = np.linalg.norm(r)
            out1[k] = p_/rn - (1 + e_@r/rn)
            en = np.linalg.norm(e_); eh = e_/en; qh = np.cross(n_, eh); Xp = X[:3]-Sr
            out2[k] = B.wrap(np.arctan2(r@qh, r@eh) - np.arctan2(Xp@qh, Xp@eh))
        return out1, out2
    u0 = np.array([B.los_vec(o) for o in obs]); ua = np.array([B.los_vec(o, o['ra_rms'], 0) for o in obs]); ud = np.array([B.los_vec(o, 0, o['de_rms']) for o in obs])
    b1, b2 = D(u0); a1, a2 = D(ua); c1, c2 = D(ud)
    s1 = np.maximum(np.hypot(a1-b1, c1-b1), 1e-30); s2 = np.maximum(np.hypot(a2-b2, c2-b2), 1e-30)
    d1, d2 = b1/s1, b2/s2
    t = (jd - T0)/365.25
    A = np.vstack([np.ones_like(t), t, t*t]).T
    res = {}
    for name, d in (('radial', d1), ('transversal', d2)):
        coef, rss, *_ = np.linalg.lstsq(A, d, rcond=None)
        rr = d - A@coef; s2_ = float(rr@rr)/max(1, len(d)-3)
        cov = s2_*np.linalg.inv(A.T@A)
        res[name] = dict(b2=float(coef[2]), z=float(coef[2]/np.sqrt(cov[2, 2])), rms=float(np.sqrt(np.mean(d*d))))
    return res

def select(name):
    obs = [o for o in B.parse(f'../raw/{name}.rwo') if o['yy'] >= 1995 and (o['yy'], o['mm']) <= (2026, 12)]
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    sel = []
    for g in B.clusters(jd_approx, 60.0):
        g = sorted(g, key=lambda i: jd_approx[i]); step = max(1, int(np.ceil(len(g)/60)))
        sel += [obs[i] for i in g[::step]]
    return B.add_times_sites(sel)

def run(name, el, E, log=print):
    t_all = time.time()
    obs = select(name); jd = np.array([o['jd'] for o in obs]); T0 = float(np.median(jd)); w = B.weights(obs)
    napp = len(B.clusters(jd, 60.0))
    r, v = B.kep2cart(B.GM_S, el[2], el[1], *np.radians(el[3:7]))
    y_jpl = np.concatenate([r+E.p(el[0])[0], v+E.v(el[0])[0]])
    y0 = propagate(E, y_jpl, el[0], [T0])[0]
    # gravity-only fit (Jacobian frozen after first evaluation)
    t1 = time.time(); p = y0.copy()
    for cyc in range(6):
        J = jac(E, p, T0, obs, range(6), False)
        p, chi_new, r_g, _, n1 = gauss_newton(E, p, T0, obs, w, J, False)
        if cyc >= 1 and abs(chi_prev - chi_new) < 1e-3*max(1.0, chi_new): chi_g = chi_new; break
        chi_prev = chi_new; chi_g = chi_new
    J = jac(E, p, T0, obs, range(6), False)
    t_grav = time.time()-t1
    rms_g = float(np.sqrt(np.mean(r_g**2)))
    # OCF-A screen
    t2 = time.time(); scr = screen(E, p, T0, obs); t_screen = time.time()-t2
    # standard: add A2
    t3 = time.time(); q = np.concatenate([p, [0.0]])
    J7 = np.zeros((2*len(obs), 7)); J7[:, :6] = J; J7[:, 6] = jac(E, q, T0, obs, [6], True)[:, 6]
    q, chi_a, r_a, C, n3 = gauss_newton(E, q, T0, obs, w, J7, True)
    t_A2 = time.time()-t3
    out = dict(name=name, status='ok', n_obs=len(obs), n_app=napp, span_yr=float((jd.max()-jd.min())/365.25),
               rms_grav=rms_g, chi2_grav=chi_g, chi2_A2=chi_a, dchi2=chi_g-chi_a,
               A2_fit=float(q[6]), sA2_fit=float(np.sqrt(C[6, 6])), screen=scr,
               cpu_s=dict(grav_fit=t_grav, ocf_screen=t_screen, A2_fit=t_A2), wall_s=time.time()-t_all)
    log(f"{name}: n={len(obs)} app={napp} span={out['span_yr']:.1f}y rms={rms_g:.2f} dchi2={out['dchi2']:.1f} A2={q[6]:.2e}+-{out['sA2_fit']:.1e} "
        f"z_T={scr['transversal']['z']:.1f} z_R={scr['radial']['z']:.1f} cpu grav={t_grav:.0f}s screen={t_screen:.0f}s A2={t_A2:.0f}s")
    return out

if __name__ == '__main__':
    els = json.load(open('elements.json')); names = sys.argv[1:]
    resf = os.environ.get('RESF', 'anom.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    E = setup()
    for nm in names:
        if nm in done: continue
        try: r = run(nm, els[nm], E, log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
