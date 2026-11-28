"""
K8b: K8 repeated without the noise sources — all accepted optical obs (any year, no thinning), radar delay/Doppler
(Arecibo, DSS-13, DSS-14, Green Bank incl. bistatic), Ceres+Pallas+Vesta+Hygiea, Earth J2. Same criteria as K8.
"""
import json, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from astropy.time import Time
from astropy.coordinates import EarthLocation
import astropy.units as u
import bench as B

AU_KM = B.AU_KM; DAY = 86400.0; JD1 = 2461420.0
ART = json.load(open('asteroids4.json')); AST = list(ART)
GM_AST = np.array([ART[a]['GM_km3s2']*DAY**2/AU_KM**3 for a in AST])
B.GMS = np.concatenate([B.GMS[:10], GM_AST])
J2E, RE = 1.0826359e-3, 6378.137/AU_KM
STN = {-1: '251', -13: '252', -14: '253'}   # -38 excluded: not Green Bank (Golevka 1995 bistatic)
SH = 2*B.GM_S/B.C_AUD**3                           # 2GM_sun/c^3 in days

class EphX:
    def __init__(self, jd0):
        self.b = B.Eph(jd0-5, JD1+5, step=0.25)
        g = np.arange(jd0-5, JD1+5, 0.25); rows = []
        B.GMS, keep = B.GMS[:10], B.GMS            # integrate perturbers in the planetary field only
        rhs = B.rhs_factory(self.b)
        for a in AST:
            el = ART[a]['el']; r, v = B.kep2cart(B.GM_S, el[2], el[1], *np.radians(el[3:7]))
            y = np.concatenate([r+self.b.p(el[0])[0], v+self.b.v(el[0])[0]])
            sb = solve_ivp(rhs, (el[0], g[0]-1), y, method='DOP853', rtol=1e-11, atol=1e-15, dense_output=True)
            sf = solve_ivp(rhs, (el[0], g[-1]+1), y, method='DOP853', rtol=1e-11, atol=1e-15, dense_output=True)
            rows.append(np.where((g < el[0])[:, None], sb.sol(np.minimum(g, el[0])).T[:, :3], sf.sol(np.maximum(g, el[0])).T[:, :3]))
        B.GMS = keep
        self.a = CubicSpline(g, np.stack(rows, 1), axis=0)
    def p(self, t): return np.vstack([self.b.p(t), self.a(t)])
    def v(self, t): return np.vstack([self.b.v(t), self.a(t, 1)])

def rhs_full(E, A2):
    base = B.rhs_factory(E); muE = B.GM_E
    def rhs(t, y):
        d = base(t, y); P = E.p(t)
        g = y[:3]-P[3]; rn = np.linalg.norm(g)
        if rn < 0.02:                                       # Earth J2 (pole = ICRF z), only matters near Earth
            z2 = (g[2]/rn)**2; f = -1.5*J2E*muE*RE**2/rn**5
            d[3:] += f*np.array([g[0]*(1-5*z2), g[1]*(1-5*z2), g[2]*(3-5*z2)])
        if A2 != 0.0:
            r = y[:3]-P[0]; vr = y[3:]-E.v(t)[0]; rr = np.linalg.norm(r)
            h = np.cross(r, vr); d[3:] += A2*np.cross(h/np.linalg.norm(h), r/rr)/rr**2
        return d
    return rhs

def dense(E, y0, T0, tmin, tmax, A2=0.0, rtol=1e-12):
    rhs = rhs_full(E, A2); sols = []
    for b in (tmin, tmax):
        if abs(b-T0) < 1e-9: continue
        s = solve_ivp(rhs, (T0, b), y0, method='DOP853', rtol=rtol, atol=1e-17, dense_output=True)
        if s.status != 0: raise RuntimeError('integration')
        sols.append((min(T0, b), max(T0, b), s.sol))
    def st(t):
        t = np.atleast_1d(np.asarray(t, float)); o = np.empty((len(t), 6)); done = np.zeros(len(t), bool)
        for lo, hi, f in sols:
            m = (~done) & (t >= lo-1e-9) & (t <= hi+1e-9)
            if m.any(): o[m] = f(t[m]).T; done |= m
        if not done.all(): o[~done] = y0
        return o
    return st

# ---------------- data ----------------
def parse_radar(path):
    out = []
    for l in open(path):
        if len(l) < 30 or l[0] == '!' or l[14] not in 'RV': continue
        s = l[20:].split()
        try:
            trx, rcx, sel = int(s[-4]), int(s[-3]), int(s[-1])
            if sel != 1 or trx not in STN or rcx not in STN: continue
            t = Time(f'{s[0]}-{s[1]}-{s[2]} {s[3]}', scale='utc')
            out.append(dict(kind=l[14], t=t, val=float(s[4]) - float(s[8]), sig=float(s[5]), trx=STN[trx], rcx=STN[rcx]))
        except (ValueError, IndexError):
            continue
    return out

def station_grid(code, t_utc):
    c = B.OC[code]; lon = np.radians(c['Longitude'])
    xyz = np.array([c['cos']*np.cos(lon), c['cos']*np.sin(lon), c['sin']])*6378.137
    loc = EarthLocation.from_geocentric(*xyz, unit=u.km)
    dt = np.linspace(-0.012, 0.0006, 64)
    p, _ = loc.get_gcrs_posvel(t_utc + dt*u.day)
    return dt, p.xyz.to(u.km).value.T/AU_KM

def load(name):
    obs = [o for o in B.parse(f'../raw/{name}.rwo') if (o['yy'], o['mm']) <= (2026, 12)]
    obs = B.add_times_sites(obs)
    rad = parse_radar(f'../raw/{name}.rwo')
    for r in rad:
        r['jd'] = r['t'].tdb.jd
        r['tdt'], r['tg'] = station_grid(r['trx'], r['t'])
        r['rdt'], r['rg'] = station_grid(r['rcx'], r['t'])
    return obs, rad

# ---------------- residuals ----------------
def resid_all(E, p, T0, D, use_A2):
    y0 = p[:6]; A2 = p[6] if use_A2 else 0.0
    st = dense(E, y0, T0, D['tmin'], D['tmax'], A2)
    jd, O = D['jd'], D['O']; tau = np.zeros(len(jd))
    for _ in range(3):
        rho = st(jd-tau)[:, :3]-O; tau = np.linalg.norm(rho, axis=1)/B.C_AUD
    ra = np.arctan2(rho[:, 1], rho[:, 0]) % (2*np.pi); dec = np.arcsin(rho[:, 2]/np.linalg.norm(rho, axis=1))
    dra = ((D['ra']-ra+np.pi) % (2*np.pi)-np.pi)*np.cos(dec)/B.ARCSEC - D['rab']
    dde = (D['dec']-dec)/B.ARCSEC - D['deb']
    out = [np.column_stack([dra, dde]).ravel()]
    rr = []
    for r in D['rad']:
        def stn(dt, which):
            g = r['tg'] if which == 't' else r['rg']; tt = r['tdt'] if which == 't' else r['rdt']
            return E.p(r['jd']+dt)[3] + np.array([np.interp(dt, tt, g[:, k]) for k in range(3)])
        def shap(a, b, t):                                  # solar Shapiro delay of one leg (days)
            S = E.p(t)[0]; ra_, rb_ = np.linalg.norm(a-S), np.linalg.norm(b-S); rho_ = np.linalg.norm(a-b)
            return SH*np.log((ra_+rb_+rho_)/(ra_+rb_-rho_))
        def rng(jdr):
            dt0 = jdr - r['jd']; rcv = stn(dt0, 'r'); td = 0.0
            for _ in range(4):
                xb = st(jdr-td)[0, :3]; td = np.linalg.norm(xb-rcv)/B.C_AUD + shap(xb, rcv, jdr)
            tb = jdr-td; tu = 0.0
            for _ in range(4):
                tx = stn(tb-tu-r['jd'], 't'); tu = np.linalg.norm(xb-tx)/B.C_AUD + shap(xb, tx, tb)
            return 0.5*(td+tu)*B.C_AUD*AU_KM
        def stv(dt, which):                                  # station barycentric velocity (AU/d)
            g = r['tg'] if which == 't' else r['rg']; tt = r['tdt'] if which == 't' else r['rdt']
            dg = np.array([np.interp(dt, 0.5*(tt[1:]+tt[:-1]), np.diff(g[:, k])/np.diff(tt)) for k in range(3)])
            return E.v(r['jd']+dt)[3] + dg
        def rrate(jdr):                                      # analytic d(range)/dt_r, first order in v/c
            c = B.C_AUD; dt0 = jdr-r['jd']; rcv = stn(dt0, 'r'); Vr = stv(dt0, 'r'); td = 0.0
            for _ in range(4):
                X = st(jdr-td)[0]; td = np.linalg.norm(X[:3]-rcv)/c
            tb = jdr-td; xb, vb = X[:3], X[3:]; nd = (xb-rcv)/np.linalg.norm(xb-rcv)
            dtd = nd@(vb-Vr)/(c + nd@vb); tu = 0.0
            for _ in range(4):
                tx = stn(tb-tu-r['jd'], 't'); tu = np.linalg.norm(xb-tx)/c
            Vt = stv(tb-tu-r['jd'], 't'); nu = (xb-tx)/np.linalg.norm(xb-tx)
            dtu = nu@(vb-Vt)/(c - nu@Vt)
            return 0.5*c*(dtd + dtu*(1-dtd))*AU_KM
        pred = rng(r['jd']) if r['kind'] == 'R' else rrate(r['jd'])
        rr.append(r['val']-pred)
    out.append(np.array(rr))
    return np.concatenate(out), st

STEPS = np.array([1e-8]*3 + [1e-10]*3 + [1e-13])
def jac(E, p, T0, D, cols, use_A2):
    n = len(D['w']); J = np.zeros((n, len(p)))
    for k in cols:
        d = np.zeros(len(p)); d[k] = STEPS[k]
        J[:, k] = -(resid_all(E, p+d, T0, D, use_A2)[0]-resid_all(E, p-d, T0, D, use_A2)[0])/(2*STEPS[k])
    return J

def gn(E, p, T0, D, J, use_A2, iters=12):
    w = D['w']; r, _ = resid_all(E, p, T0, D, use_A2); chi = float((w*r*r).sum())
    for _ in range(iters):
        N = J.T@(w[:, None]*J); dx = np.linalg.solve(N, J.T@(w*r)); lam = 1.0
        while True:
            pn = p+lam*dx; rn, _ = resid_all(E, pn, T0, D, use_A2); cn = float((w*rn*rn).sum())
            if cn <= chi or lam < 0.02: break
            lam *= 0.3
        gain = chi-cn
        if cn <= chi: p, r, chi = pn, rn, cn
        if gain < 1e-3*max(1.0, chi): break
    return p, chi, r, np.linalg.inv(J.T@(w[:, None]*J))

def screen(E, st, T0, obs, D):
    jd, O = D['jd'], D['O']
    def Dvals(U):
        o1, o2 = np.empty(len(jd)), np.empty(len(jd))
        X0 = st(jd)
        for k in range(len(jd)):
            Sk = E.p(jd[k])[0]; n_, p_, e_ = B.invariants(X0[k, :3]-Sk, X0[k, 3:]-E.v(jd[k])[0])
            rho = -n_@(O[k]-Sk)/(n_@U[k]); tr = jd[k]-abs(rho)/B.C_AUD
            X = st(tr)[0]; Sr = E.p(tr)[0]; n_, p_, e_ = B.invariants(X[:3]-Sr, X[3:]-E.v(tr)[0])
            rho = -n_@(O[k]-Sr)/(n_@U[k]); r = O[k]-Sr+rho*U[k]; rn = np.linalg.norm(r)
            o1[k] = p_/rn - (1 + e_@r/rn)
            en = np.linalg.norm(e_); eh = e_/en; qh = np.cross(n_, eh); Xp = X[:3]-Sr
            o2[k] = B.wrap(np.arctan2(r@qh, r@eh) - np.arctan2(Xp@qh, Xp@eh))
        return o1, o2
    b1, b2 = Dvals(D['u']); a1, a2 = Dvals(D['upa']); c1, c2 = Dvals(D['upd'])
    s1 = np.maximum(np.hypot(a1-b1, c1-b1), 1e-30); s2 = np.maximum(np.hypot(a2-b2, c2-b2), 1e-30)
    t = (jd-T0)/365.25; A = np.vstack([np.ones_like(t), t, t*t]).T; res = {}
    for name, d in (('radial', b1/s1), ('transversal', b2/s2)):
        coef = np.linalg.lstsq(A, d, rcond=None)[0]; rr = d-A@coef; s2_ = float(rr@rr)/max(1, len(d)-3)
        cov = s2_*np.linalg.inv(A.T@A); res[name] = dict(b2=float(coef[2]), z=float(coef[2]/np.sqrt(cov[2, 2])))
    return res

def run(name, el, log=print):
    t_all = time.time()
    obs, rad = load(name)
    jd = np.array([o['jd'] for o in obs]); T0 = float(np.median(jd))
    E = EphX(min(jd.min(), min([r['jd'] for r in rad], default=jd.min()))-2)
    D = dict(jd=jd, O=np.array([E.p(o['jd'])[3]+o['site'] for o in obs]),
             ra=np.radians([o['ra'] for o in obs]), dec=np.radians([o['dec'] for o in obs]),
             rab=np.array([o['ra_bias'] for o in obs]), deb=np.array([o['de_bias'] for o in obs]),
             u=np.array([B.los_vec(o) for o in obs]), upa=np.array([B.los_vec(o, o['ra_rms'], 0) for o in obs]),
             upd=np.array([B.los_vec(o, 0, o['de_rms']) for o in obs]), rad=rad)
    D['w'] = np.concatenate([B.weights(obs), [1/r['sig']**2 for r in rad]])
    allt = np.concatenate([jd, [r['jd'] for r in rad]]); D['tmin'], D['tmax'] = allt.min()-0.05, allt.max()+0.01
    r_, v_ = B.kep2cart(B.GM_S, el[2], el[1], *np.radians(el[3:7]))
    y_jpl = np.concatenate([r_+E.p(el[0])[0], v_+E.v(el[0])[0]])
    y0 = dense(E, y_jpl, el[0], min(el[0], T0)-1, max(el[0], T0)+1)(T0)[0]
    t1 = time.time(); p = y0.copy()
    Dopt = dict(D, rad=[], w=D['w'][:2*len(obs)])
    for stage in (Dopt, D):                                 # stage 1: optical only; stage 2: + radar
        chi_prev = None
        for cyc in range(8):
            J = jac(E, p, T0, stage, range(6), False)
            p, chi_g, r_g, _ = gn(E, p, T0, stage, J, False)
            if chi_prev is not None and abs(chi_prev-chi_g) < 1e-3*max(1.0, chi_g): break
            chi_prev = chi_g
    J = jac(E, p, T0, D, range(6), False); t_grav = time.time()-t1
    nopt = 2*len(obs); rms_opt = float(np.sqrt(np.mean(r_g[:nopt]**2)))
    rad_norm = (r_g[nopt:]*np.sqrt(D['w'][nopt:])).tolist()
    t2 = time.time(); _, st = resid_all(E, p, T0, D, False); scr = screen(E, st, T0, obs, D); t_scr = time.time()-t2
    t3 = time.time(); q = np.concatenate([p, [0.0]]); J7 = np.zeros((len(D['w']), 7)); J7[:, :6] = J
    J7[:, 6] = jac(E, q, T0, D, [6], True)[:, 6]
    q, chi_a, r_a, C = gn(E, q, T0, D, J7, True)
    J7 = jac(E, q, T0, D, range(7), True); q, chi_a, r_a, C = gn(E, q, T0, D, J7, True)
    t_a2 = time.time()-t3
    out = dict(name=name, status='ok', n_opt=len(obs), n_rad=len(rad), span_yr=float((allt.max()-allt.min())/365.25),
               rms_opt=rms_opt, rad_norm_res_grav=rad_norm, chi2_grav=chi_g, chi2_A2=chi_a, dchi2=chi_g-chi_a,
               A2_fit=float(q[6]), sA2_fit=float(np.sqrt(C[6, 6])), chi2_red_A2=float(chi_a/(len(D['w'])-7)), screen=scr,
               cpu_s=dict(grav_fit=t_grav, ocf_screen=t_scr, A2_fit=t_a2), wall_s=time.time()-t_all)
    log(f"{name}: opt={len(obs)} rad={len(rad)} span={out['span_yr']:.0f}y rms={rms_opt:.2f} dchi2={out['dchi2']:.1f} "
        f"A2={q[6]:.2e}+-{out['sA2_fit']:.1e} chi2red={out['chi2_red_A2']:.2f} z_T={scr['transversal']['z']:+.1f} z_R={scr['radial']['z']:+.1f} "
        f"cpu g={t_grav:.0f} s={t_scr:.0f} a={t_a2:.0f} ({out['wall_s']:.0f}s)")
    return out

if __name__ == '__main__':
    els = json.load(open('elements.json')); names = sys.argv[1:]
    resf = os.environ.get('RESF', 'full.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in names:
        if nm in done: continue
        try: r = run(nm, els[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
