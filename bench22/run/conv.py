"""
K7: test of the 'fast convergence' claim (95% candidate reduction with the truth kept, 30 d vs 90 d).
Real astrometry of 22 NEAs; admissible-region ensemble from the first 12 h; data arrive in arcs T.
Survival: score <= chi2_0.9973(dof), same rule for every method (dof = 2n; n for V1).
"""
import json, os, sys, time
import numpy as np
from scipy.stats import chi2 as CHI2
from scipy.integrate import solve_ivp
from bench import (Eph, parse, add_times_sites, clusters, lsq, invariants, los_vec, kepler_pos, resid_one,
                   rhs_factory, kep2cart, wrap, GM_S, GM_E, C_AUD, AU_KM, ARCSEC)

ARCS = [0.5, 2, 5, 10, 20, 30, 60, 90]
METHODS = ['chi2', 'chi2_2b', 'V1', 'V2', 'V3']

def dense(E, y0, T0, tmin, tmax):
    rhs = rhs_factory(E)
    def hit(t, y): return np.linalg.norm(y[:3]-E.p(t)[3]) - 4.3e-5
    hit.terminal = True
    sols = []
    for a, b in ((T0, tmin), (T0, tmax)):
        if (b-a)*(1 if b > a else -1) <= 0: continue
        s = solve_ivp(rhs, (a, b), y0, method='DOP853', rtol=1e-10, atol=1e-15, dense_output=True, events=hit)
        if s.status != 0: raise RuntimeError('integration/impact')
        sols.append((min(a, b), max(a, b), s.sol))
    def st(t):
        t = np.atleast_1d(np.asarray(t, float)); out = np.empty((len(t), 6))
        done = np.zeros(len(t), bool)
        for lo, hi, f in sols:
            m = (~done) & (t >= lo-1e-9) & (t <= hi+1e-9)
            if m.any(): out[m] = f(t[m]).T; done |= m
        if not done.all(): out[~done] = y0
        return out
    return st

def radec_arr(rho):
    ra = np.arctan2(rho[:, 1], rho[:, 0]) % (2*np.pi); dec = np.arcsin(rho[:, 2]/np.linalg.norm(rho, axis=1)); return ra, dec

def kepler_arr(r0, v0, dt):
    rn = np.linalg.norm(r0); a = 1/(2/rn - (v0@v0)/GM_S); n = np.sqrt(GM_S/a**3)
    ecE0 = 1-rn/a; esE0 = (r0@v0)/np.sqrt(GM_S*a); e = np.hypot(ecE0, esE0); E0 = np.arctan2(esE0, ecE0)
    M = E0-e*np.sin(E0)+n*dt; Ek = M.copy()
    for _ in range(25): Ek -= (Ek-e*np.sin(Ek)-M)/(1-e*np.cos(Ek))
    dE = Ek-E0; f = 1-a/rn*(1-np.cos(dE)); g = dt-(dE-np.sin(dE))/n
    return f[:, None]*r0 + g[:, None]*v0

def contribs(E, y0, T0, D):
    """vectorised per-observation contributions. D: dict of observation arrays."""
    n = len(D['jd']); out = {m: np.full(n, np.inf) for m in METHODS}
    jd, O = D['jd'], D['O']
    S0, V0 = E.p(T0)[0], E.v(T0)[0]; r0, v0 = y0[:3]-S0, y0[3:]-V0
    bound = (v0@v0)/2 - GM_S/np.linalg.norm(r0) < 0
    def resid(rho):
        ra, dec = radec_arr(rho)
        dra = ((D['ra']-ra+np.pi) % (2*np.pi)-np.pi)*np.cos(dec)/ARCSEC - D['rab']
        dde = (D['dec']-dec)/ARCSEC - D['deb']
        return D['w1']*dra**2 + D['w2']*dde**2
    try: st = dense(E, y0, T0, jd.min()-0.05, jd.max()+0.01)
    except Exception: st = None
    if st is not None:
        tau = np.zeros(n)
        for _ in range(3):
            rho = st(jd-tau)[:, :3]-O; tau = np.linalg.norm(rho, axis=1)/C_AUD
        out['chi2'] = resid(rho)
    if bound:
        tau = np.zeros(n)
        for _ in range(3):
            x = kepler_arr(r0, v0, jd-tau-T0) + E.s(jd-tau)[:, 0, :]; rho = x-O; tau = np.linalg.norm(rho, axis=1)/C_AUD
        out['chi2_2b'] = resid(rho)
    nI, pI, eI = invariants(r0, v0); enI = np.linalg.norm(eI)
    def los_D(u, N_, P_, E_, mode, M0=None, nm=None, Xprop=None):
        den = (u*N_).sum(1); den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        S = E.s(jd)[:, 0, :]; rho = -((O-S)*N_).sum(1)/den; tr = jd-np.abs(rho)/C_AUD
        S = E.s(tr)[:, 0, :]; rho = -((O-S)*N_).sum(1)/den; r = O-S+rho[:, None]*u; rn = np.linalg.norm(r, axis=1)
        d1 = P_/rn - (1 + (r*E_).sum(1)/rn)
        if mode == 'V1': return d1, np.zeros(n), tr
        en = np.linalg.norm(E_, axis=-1) if E_.ndim > 1 else np.full(n, np.linalg.norm(E_))
        eh = E_/ (en[:, None] if E_.ndim > 1 else en[0]); qh = np.cross(N_, eh)
        th = np.arctan2((r*qh).sum(1), (r*eh).sum(1))
        if mode == 'V2':
            Ek = 2*np.arctan2(np.sqrt(1-en)*np.sin(th/2), np.sqrt(1+en)*np.cos(th/2))
            d2 = wrap(Ek-en*np.sin(Ek) - (M0 + nm*(tr-T0)))
        else:
            Xp = Xprop - S; d2 = wrap(th - np.arctan2((Xp*qh).sum(1), (Xp*eh).sum(1)))
        return d1, d2, tr
    def score(mode, **kw):
        b1, b2, tr = los_D(D['u'], mode=mode, **kw)
        a1, a2, _ = los_D(D['upa'], mode=mode, **kw); c1, c2, _ = los_D(D['upd'], mode=mode, **kw)
        s1 = np.maximum(np.hypot(a1-b1, c1-b1), 1e-30); s2 = np.maximum(np.hypot(a2-b2, c2-b2), 1e-30)
        return (b1/s1)**2 + (0 if mode == 'V1' else (b2/s2)**2)
    NI = np.tile(nI, (n, 1)); EI = np.tile(eI, (n, 1))
    out['V1'] = score('V1', N_=NI, P_=pI, E_=EI)
    if bound and enI < 1:
        ehI = eI/enI; qhI = np.cross(nI, ehI); aI = pI/(1-enI**2); nm = np.sqrt(GM_S/aI**3)
        th0 = np.arctan2(r0@qhI, r0@ehI); E0 = 2*np.arctan2(np.sqrt(1-enI)*np.sin(th0/2), np.sqrt(1+enI)*np.cos(th0/2))
        out['V2'] = score('V2', N_=NI, P_=pI, E_=EI, M0=E0-enI*np.sin(E0), nm=nm)
    if st is not None:
        den = (D['u']*nI).sum(1); den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        rho0 = -((O-E.s(jd)[:, 0, :])*nI).sum(1)/den; tr0 = jd-np.abs(rho0)/C_AUD
        X = st(tr0); S = E.s(tr0)[:, 0, :]; Vs = E.s(tr0, 1)[:, 0, :]
        rX, vX = X[:, :3]-S, X[:, 3:]-Vs; h = np.cross(rX, vX); hn = np.linalg.norm(h, axis=1)
        N3 = h/hn[:, None]; P3 = hn**2/GM_S; E3 = np.cross(vX, h)/GM_S - rX/np.linalg.norm(rX, axis=1)[:, None]
        if (np.linalg.norm(E3, axis=1) < 1).all():
            out['V3'] = score('V3', N_=N3, P_=P3, E_=E3, Xprop=X[:, :3])
    return out

def attributable(E, first):
    jd = np.array([o['jd'] for o in first]); ta = jd.mean(); dt = jd-ta
    ra = np.unwrap(np.radians([o['ra'] - o['ra_bias']/3600/np.cos(np.radians(o['dec'])) for o in first]))
    de = np.radians([o['dec'] - o['de_bias']/3600 for o in first])
    A = np.vstack([np.ones_like(dt), dt]).T
    (a0, a1), (d0, d1) = np.linalg.lstsq(A, ra, rcond=None)[0], np.linalg.lstsq(A, de, rcond=None)[0]
    u = np.array([np.cos(d0)*np.cos(a0), np.cos(d0)*np.sin(a0), np.sin(d0)])
    du = np.array([-np.sin(d0)*np.cos(a0)*d1 - np.cos(d0)*np.sin(a0)*a1,
                   -np.sin(d0)*np.sin(a0)*d1 + np.cos(d0)*np.cos(a0)*a1, np.cos(d0)*d1])
    k = int(np.argmin(np.abs(dt)))
    # observer at ta: geocentre + site rotated to ta (site GCRS at its own epoch, rotated by Earth spin), with spin velocity
    OM = 2*np.pi*1.00273781191135448                     # rad/day (sidereal)
    ang = OM*(ta - first[k]['jd']); c, s_ = np.cos(ang), np.sin(ang)
    st0 = first[k]['site']; site = np.array([c*st0[0]-s_*st0[1], s_*st0[0]+c*st0[1], st0[2]])
    O = E.p(ta)[3] + site; Od = E.v(ta)[3] + np.cross([0, 0, OM], site)
    return ta, u, du, O, Od

def ar_ensemble(E, ta, u, du, O, Od, N, rng):
    S, Vs = E.p(ta)[0], E.v(ta)[0]; Pe, Ve = E.p(ta)[3], E.v(ta)[3]; out = []; tries = 0
    while len(out) < N and tries < 200000:
        tries += 1
        rho = 10**rng.uniform(-4, np.log10(5)); rd = rng.uniform(-0.05, 0.05)
        r = O + rho*u; v = Od + rd*u + rho*du            # state at ta - rho/c (light-time)
        r = r + v*(rho/C_AUD)                             # move to ta
        rh, vh = r-S, v-Vs
        if (vh@vh)/2 - GM_S/np.linalg.norm(rh) >= 0: continue
        rg, vg = r-Pe, v-Ve
        if np.linalg.norm(rg) < 0.0062 and (vg@vg)/2 - GM_E/np.linalg.norm(rg) < 0: continue
        out.append(np.concatenate([r, v]))
    return np.array(out), tries

def run(name, el, N=500, cap=300, seed=7, log=print):
    t_start = time.time()
    obs = parse(f'../raw/{name}.rwo')
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    g = max(clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = add_times_sites(app); jds = np.array([o['jd'] for o in app]); t0 = jds.min()
    first = [o for o in app if o['jd'] <= t0+0.5]
    if len(first) < 3: first = sorted(app, key=lambda o: o['jd'])[:3]
    E = Eph(min(jds.min(), el[0])-5, max(jds.max(), el[0])+5)
    ta, u, du, O, Od = attributable(E, first)
    r, v = kep2cart(GM_S, el[2], el[1], *np.radians(el[3:7]))
    y_jpl = np.concatenate([r+E.p(el[0])[0], v+E.v(el[0])[0]])
    st = dense(E, y_jpl, el[0], min(el[0], ta)-1, max(el[0], ta)+1); y_guess = st(ta)[0]
    y_ref, _, _, res_ref = lsq(E, y_guess, ta, app)
    rms_ref = float(np.sqrt(np.mean(res_ref**2)))
    rng = np.random.default_rng(seed)
    ens, tries = ar_ensemble(E, ta, u, du, O, Od, N, rng)
    cands = np.vstack([y_ref[None, :], ens])
    win = [o for o in app if o['jd'] <= t0+max(ARCS)]
    step = max(1, int(np.ceil(len(win)/cap))); sc = win[::step]
    for o in first:                                   # always keep the discovery night
        if o not in sc: sc.append(o)
    sc.sort(key=lambda o: o['jd'])
    jsc = np.array([o['jd'] for o in sc])
    D = dict(jd=jsc, O=np.array([E.p(o['jd'])[3]+o['site'] for o in sc]), u=np.array([los_vec(o) for o in sc]),
             upa=np.array([los_vec(o, o['ra_rms'], 0) for o in sc]), upd=np.array([los_vec(o, 0, o['de_rms']) for o in sc]),
             ra=np.radians([o['ra'] for o in sc]), dec=np.radians([o['dec'] for o in sc]),
             rab=np.array([o['ra_bias'] for o in sc]), deb=np.array([o['de_bias'] for o in sc]),
             w1=np.array([1/o['ra_rms']**2 for o in sc]), w2=np.array([1/o['de_rms']**2 for o in sc]))
    C = {m: np.zeros((len(cands), len(sc))) for m in METHODS}; cpu = 0.0
    for i, y in enumerate(cands):
        a = time.time(); c = contribs(E, y, ta, D); cpu += time.time()-a
        for m in METHODS: C[m][i] = c[m]
    res = dict(name=name, status='ok', rms_ref=rms_ref, n_first=len(first), n_ens=len(ens), ar_tries=tries,
               t0=float(t0), arcs={}, cpu_s=cpu)
    for T in ARCS:
        msk = jsc <= t0+T; n = int(msk.sum())
        if n < 3: continue
        rec = dict(n_obs=n)
        for m in METHODS:
            s = C[m][:, msk].sum(1); dof = n if m == 'V1' else 2*n
            thr = CHI2.ppf(0.9973, dof); alive = s <= thr
            rec[m] = dict(survivors=int(alive.sum()), ref_alive=bool(alive[0]), frac=float(alive.sum()/len(cands)))
        res['arcs'][str(T)] = rec
    res['T95'] = {}; res['ref_lost_at'] = {}
    for m in METHODS:
        t95 = None; lost = None
        for T in ARCS:
            r_ = res['arcs'].get(str(T))
            if r_ is None: continue
            if not r_[m]['ref_alive'] and lost is None: lost = T
            if t95 is None and r_[m]['ref_alive'] and r_[m]['survivors'] <= 0.05*len(cands): t95 = T
        res['T95'][m] = t95; res['ref_lost_at'][m] = lost
    res['wall_s'] = time.time()-t_start
    log(f"{name}: first={len(first)} rms_ref={rms_ref:.2f} T95={res['T95']} lost={res['ref_lost_at']} ({res['wall_s']:.0f}s)")
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json')); names = sys.argv[1:]
    resf = os.environ.get('RESF', 'conv.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in names:
        if nm in done: continue
        try: r = run(nm, els[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
