"""
K6 benchmark: OCF-LOS V2 vs two-body chi^2 (plus full chi^2, V1, V3) on real NEA astrometry (ESA NEOCC .rwo).
Protocol fixed before data were seen (see the OCF-A doc, section 11):
  test arc   = apparition (gap > 60 d) with most accepted ground-based optical obs
  short arc  = first three nights (gap > 0.5 d) of that apparition (extended until >= 6 obs)
  ensemble   = 500 orbits drawn at 5 sigma from the short-arc covariance + reference orbit as candidate #0
  reference  = full-model least-squares fit to all accepted obs of the test apparition, started from JPL elements
  metrics    = reference kept in top 22/500, rank of reference, Spearman vs full chi^2, CPU
Deviations from the protocol (declared): scoring set thinned to <= 300 obs per object (compute);
reference fit uses the test apparition only (not all apparitions), see doc.
"""
import json, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.stats import spearmanr
import de421
from jplephem import Ephemeris
from astropy.time import Time
from astropy.utils import iers
iers.conf.auto_download = False
from astropy.coordinates import EarthLocation
import astropy.units as u
import mpc_obscodes

AU_KM = 1.495978707e8; C_AUD = 299792.458*86400/AU_KM
K = 0.01720209895; GM_S = K**2; EMRAT = 81.30056907419062
GM_EMB = GM_S/328900.5596; GM_E = GM_EMB*EMRAT/(1+EMRAT); GM_M = GM_EMB/(1+EMRAT)
R = dict(mercury=6023600.0, venus=408523.71, mars=3098708.0, jupiter=1047.3486, saturn=3497.898, uranus=22902.98, neptune=19412.24)
GMS = np.array([GM_S, GM_S/R['mercury'], GM_S/R['venus'], GM_E, GM_M, GM_S/R['mars'], GM_S/R['jupiter'], GM_S/R['saturn'],
                GM_S/R['uranus'], GM_S/R['neptune']])
ARCSEC = np.pi/180/3600
OC = json.load(open(os.path.join(os.path.dirname(mpc_obscodes.__file__), 'obscodes_extended.json')))
_E = Ephemeris(de421)
EPS = np.radians(84381.448/3600)
RQ = np.array([[1, 0, 0], [0, np.cos(EPS), -np.sin(EPS)], [0, np.sin(EPS), np.cos(EPS)]])

class Eph:
    def __init__(self, jd0, jd1, step=0.125):
        g = np.arange(jd0, jd1+step, step)
        P = {n: _E.position(n, g)/AU_KM for n in ('sun', 'mercury', 'venus', 'earthmoon', 'moon', 'mars', 'jupiter', 'saturn', 'uranus', 'neptune')}
        earth = P['earthmoon'] - P['moon']/(1+EMRAT); moon = earth + P['moon']
        T = np.stack([P['sun'], P['mercury'], P['venus'], earth, moon, P['mars'], P['jupiter'], P['saturn'], P['uranus'], P['neptune']], 0)
        self.s = CubicSpline(g, np.transpose(T, (2, 0, 1)), axis=0)
    def p(self, t): return self.s(t)
    def v(self, t): return self.s(t, 1)

def rhs_factory(E):
    def rhs(t, y):
        x, v = y[:3], y[3:]; P = E.p(t); d = P-x; dn = np.linalg.norm(d, axis=1)
        a = (GMS[:, None]*d/dn[:, None]**3).sum(0)
        r = x-P[0]; vr = v-E.v(t)[0]; rn = dn[0]
        a += GM_S/(C_AUD**2*rn**3)*((4*GM_S/rn - vr@vr)*r + 4*(r@vr)*vr)
        return np.concatenate([v, a])
    return rhs

def propagate(E, y0, T0, times, rtol=1e-11):
    times = np.asarray(times, float)
    ut, inv = np.unique(times, return_inverse=True)
    return _propagate_unique(E, y0, T0, ut, rtol)[inv]

def _propagate_unique(E, y0, T0, times, rtol):
    order = np.argsort(times); out = np.empty((len(times), 6)); rhs = rhs_factory(E)
    for sgn in (-1, 1):
        m = (times[order] < T0) if sgn < 0 else (times[order] >= T0)
        te = times[order][m]
        if len(te) == 0: continue
        te = te[::-1] if sgn < 0 else te
        s = solve_ivp(rhs, (T0, te[-1]), y0, method='DOP853', rtol=rtol, atol=1e-15, t_eval=te)
        if s.status != 0 or s.y.shape[1] != len(te): raise RuntimeError('integration failed')
        Y = s.y.T[::-1] if sgn < 0 else s.y.T
        out[order[m]] = Y
    return out

def kep2cart(mu, a, e, i, Om, w, M):
    E_ = M
    for _ in range(60): E_ -= (E_-e*np.sin(E_)-M)/(1-e*np.cos(E_))
    nu = 2*np.arctan2(np.sqrt(1+e)*np.sin(E_/2), np.sqrt(1-e)*np.cos(E_/2)); p = a*(1-e*e); r = p/(1+e*np.cos(nu))
    rp = np.array([r*np.cos(nu), r*np.sin(nu), 0]); vp = np.sqrt(mu/p)*np.array([-np.sin(nu), e+np.cos(nu), 0])
    cO, sO, ci, si, cw, sw = np.cos(Om), np.sin(Om), np.cos(i), np.sin(i), np.cos(w), np.sin(w)
    Rm = np.array([[cO*cw-sO*sw*ci, -cO*sw-sO*cw*ci, sO*si], [sO*cw+cO*sw*ci, -sO*sw+cO*cw*ci, -cO*si], [sw*si, cw*si, ci]])
    return RQ@(Rm@rp), RQ@(Rm@vp)

# ---------------- observations ----------------
def parse(path):
    out = []
    for l in open(path):
        if len(l) < 30 or l[0] == '!' or l[14] != 'O': continue
        s = l[20:].split()
        try:
            code = s[-4]; o = OC.get(code)
            if not o or o.get('cos') is None or (o['cos'] == 0 and o['sin'] == 0): continue
            yy, mm, dd = int(s[0]), int(s[1]), float(s[2])
            ra = (int(s[4]) + int(s[5])/60 + float(s[6])/3600)*15
            dsg = s[12]; sg = -1 if dsg.startswith('-') else 1
            dec = sg*(abs(int(dsg)) + int(s[13])/60 + float(s[14])/3600)
            rec = dict(yy=yy, mm=mm, dd=dd, ra=ra, dec=dec, ra_rms=float(s[8]), de_rms=float(s[16]),
                       ra_bias=float(s[10]), de_bias=float(s[18]), code=code, acc=int(s[-2]))
        except (ValueError, IndexError):
            continue
        if rec['acc'] != 1 or rec['ra_rms'] <= 0 or rec['de_rms'] <= 0: continue
        out.append(rec)
    return out

def add_times_sites(obs):
    if not obs: return obs
    base = Time([f"{o['yy']:04d}-{o['mm']:02d}-{int(o['dd']):02d}" for o in obs], scale='utc')
    t = base + np.array([o['dd']-int(o['dd']) for o in obs])*u.day
    jd = t.tdb.jd
    xyz = []
    for o in obs:
        c = OC[o['code']]; lon = np.radians(c['Longitude'])
        xyz.append(np.array([c['cos']*np.cos(lon), c['cos']*np.sin(lon), c['sin']])*6378.137)
    xyz = np.array(xyz)
    loc = EarthLocation.from_geocentric(xyz[:, 0], xyz[:, 1], xyz[:, 2], unit=u.km)
    p, _ = loc.get_gcrs_posvel(t)
    site = p.xyz.to(u.km).value.T/AU_KM
    for k, o in enumerate(obs):
        o['jd'] = float(jd[k]); o['site'] = site[k]
    return obs

def clusters(jds, gap):
    idx = np.argsort(jds); groups = [[idx[0]]]
    for a, b in zip(idx[:-1], idx[1:]):
        (groups[-1].append(b) if jds[b]-jds[a] <= gap else groups.append([b]))
    return groups

# ---------------- residuals / scores ----------------
def radec(rho):
    return np.arctan2(rho[1], rho[0]) % (2*np.pi), np.arcsin(rho[2]/np.linalg.norm(rho))

def resid_one(o, rho):
    ra, dec = radec(rho)
    return (((np.radians(o['ra'])-ra+np.pi) % (2*np.pi)-np.pi)*np.cos(dec)/ARCSEC - o['ra_bias'],
            (np.radians(o['dec'])-dec)/ARCSEC - o['de_bias'])

def resid_full(E, y0, T0, obs):
    jds = np.array([o['jd'] for o in obs]); n = len(jds)
    X = propagate(E, y0, T0, np.concatenate([jds, jds-0.01]))
    out = np.empty(2*n)
    for k, o in enumerate(obs):
        ob = E.p(o['jd'])[3] + o['site']; x1, x0 = X[k, :3], X[n+k, :3]
        tau = np.linalg.norm(x1-ob)/C_AUD
        for _ in range(2):
            x = x1+(x0-x1)*(tau/0.01); rho = x-ob; tau = np.linalg.norm(rho)/C_AUD
        out[2*k:2*k+2] = resid_one(o, rho)
    return out

def weights(obs): return np.concatenate([[1/o['ra_rms']**2, 1/o['de_rms']**2] for o in obs])

def kepler_pos(r0, v0, dt):
    rn = np.linalg.norm(r0); en = (v0@v0)/2 - GM_S/rn
    if en >= 0: return None
    a = -GM_S/(2*en); n = np.sqrt(GM_S/a**3)
    ecE0 = 1-rn/a; esE0 = (r0@v0)/np.sqrt(GM_S*a); e = np.hypot(ecE0, esE0); E0 = np.arctan2(esE0, ecE0)
    M = E0 - e*np.sin(E0) + n*dt; Ek = M
    for _ in range(40): Ek -= (Ek-e*np.sin(Ek)-M)/(1-e*np.cos(Ek))
    dE = Ek-E0; f = 1-a/rn*(1-np.cos(dE)); g = dt-(dE-np.sin(dE))/n
    return f*r0+g*v0

def chi2_2b(E, y0, T0, obs, w):
    S0, V0 = E.p(T0)[0], E.v(T0)[0]; r0, v0 = y0[:3]-S0, y0[3:]-V0
    if (v0@v0)/2 - GM_S/np.linalg.norm(r0) >= 0: return np.inf
    res = np.empty(2*len(obs))
    for k, o in enumerate(obs):
        ob = E.p(o['jd'])[3]+o['site']; tau = 0.0
        for _ in range(3):
            x = kepler_pos(r0, v0, o['jd']-tau-T0) + E.p(o['jd']-tau)[0]; rho = x-ob; tau = np.linalg.norm(rho)/C_AUD
        res[2*k:2*k+2] = resid_one(o, rho)
    return float((w*res**2).sum())

def invariants(r, v):
    h = np.cross(r, v); p = (h@h)/GM_S; n = h/np.linalg.norm(h); e = np.cross(v, h)/GM_S - r/np.linalg.norm(r)
    return n, p, e

def los_vec(o, dra=0.0, dde=0.0):
    ra = np.radians(o['ra'] + (dra - o['ra_bias'])/3600/np.cos(np.radians(o['dec']))); dec = np.radians(o['dec'] + (dde - o['de_bias'])/3600)
    return np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])

def wrap(x): return (x+np.pi) % (2*np.pi)-np.pi

def ocf_los(E, y0, T0, ctx, mode, prop=None):
    """returns (D1, D2) arrays; None if invalid (two-body hyperbolic for V2)."""
    S0, V0 = E.p(T0)[0], E.v(T0)[0]
    if mode in ('V1', 'V2'):
        n, p, e = invariants(y0[:3]-S0, y0[3:]-V0); en = np.linalg.norm(e)
        if mode == 'V2':
            if en >= 1: return None
            eh = e/en; qh = np.cross(n, eh); a = p/(1-en**2); nm = np.sqrt(GM_S/a**3)
            r0 = y0[:3]-S0; th0 = np.arctan2(r0@qh, r0@eh)
            E0 = 2*np.arctan2(np.sqrt(1-en)*np.sin(th0/2), np.sqrt(1+en)*np.cos(th0/2)); M0 = E0-en*np.sin(E0)
    D1 = np.empty(len(ctx)); D2 = np.empty(len(ctx))
    for k, c in enumerate(ctx):
        if mode == 'V3':
            X = prop[k]; n, p, e = invariants(X[:3]-E.p(c['tr'])[0], X[3:]-E.v(c['tr'])[0]); en = np.linalg.norm(e)
            eh = e/en; qh = np.cross(n, eh)
        u_ = c['u']; den = n@u_
        if abs(den) < 1e-12: den = 1e-12
        S = E.p(c['tr'])[0]; rho = -n@(c['O']-S)/den; r = c['O']-S+rho*u_; rn = np.linalg.norm(r)
        D1[k] = p/rn - (1 + e@r/rn)
        if mode == 'V2':
            th = np.arctan2(r@qh, r@eh)
            Ek = 2*np.arctan2(np.sqrt(1-en)*np.sin(th/2), np.sqrt(1+en)*np.cos(th/2))
            D2[k] = wrap(Ek-en*np.sin(Ek) - (M0 + nm*(c['tr']-T0)))
        elif mode == 'V3':
            Xp = prop[k][:3]-S; D2[k] = wrap(np.arctan2(r@qh, r@eh) - np.arctan2(Xp@qh, Xp@eh))
    return D1, (D2 if mode != 'V1' else None)

def ocf_score(D, sig):
    if D is None: return np.inf
    D1, D2 = D; s = ((D1/sig[0])**2).sum()
    if D2 is not None: s += ((D2/sig[1])**2).sum()
    return float(s)

def noise_map(E, y_ref, T0, ctx, mode, prop=None):
    base = ocf_los(E, y_ref, T0, ctx, mode, prop)
    s1 = np.zeros(len(ctx)); s2 = np.zeros(len(ctx))
    for k, c in enumerate(ctx):
        o = c['o']; d1 = []; d2 = []
        for dra, dde in ((o['ra_rms'], 0), (0, o['de_rms'])):
            cc = [dict(c, u=los_vec(o, dra, dde))]
            D = ocf_los(E, y_ref, T0, cc, mode, None if prop is None else prop[k:k+1])
            d1.append(D[0][0]-base[0][k]); d2.append(0 if D[1] is None else D[1][0]-base[1][k])
        s1[k] = np.hypot(*d1); s2[k] = np.hypot(*d2)
    return np.maximum(s1, 1e-30), np.maximum(s2, 1e-30)

# ---------------- least squares ----------------
def lsq(E, y0, T0, obs, iters=10):
    w = weights(obs); p = y0.copy(); steps = np.array([1e-8]*3+[1e-10]*3); last = None
    for it in range(iters):
        r0 = resid_full(E, p, T0, obs); chi = float((w*r0**2).sum())
        if last is not None and abs(last-chi) < 1e-3*max(1, chi): break
        J = np.empty((len(r0), 6))
        for k in range(6):
            d = np.zeros(6); d[k] = steps[k]
            J[:, k] = -(resid_full(E, p+d, T0, obs)-resid_full(E, p-d, T0, obs))/(2*steps[k])
        N = J.T@(w[:, None]*J); dx = np.linalg.solve(N, J.T@(w*r0))
        # damped step if chi2 increases
        lam = 1.0
        for _ in range(6):
            pn = p+lam*dx; cn = float((w*resid_full(E, pn, T0, obs)**2).sum())
            if cn <= chi or lam < 0.05: break
            lam *= 0.3
        p = pn; last = chi
    r0 = resid_full(E, p, T0, obs); chi = float((w*r0**2).sum())
    J = np.empty((len(r0), 6))
    for k in range(6):
        d = np.zeros(6); d[k] = steps[k]; J[:, k] = -(resid_full(E, p+d, T0, obs)-resid_full(E, p-d, T0, obs))/(2*steps[k])
    N = J.T@(w[:, None]*J)
    return p, np.linalg.inv(N), chi, r0

# ---------------- one object ----------------
def run_object(name, path, el, N=500, inflate=5.0, cap=300, seed=1, log=print):
    t_start = time.time()
    obs = parse(path)
    if len(obs) < 20: return dict(name=name, status='poucos dados', n_obs=len(obs))
    # apparitions on approximate JD (UTC-like) before expensive time conversion
    jd_approx = np.array([Time(f"{o['yy']:04d}-{o['mm']:02d}-01", scale='utc').jd + o['dd']-1 for o in obs]) if len(obs) < 3000 else None
    if jd_approx is None:
        jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    groups = clusters(jd_approx, 60.0)
    g = max(groups, key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = add_times_sites(app)
    jds = np.array([o['jd'] for o in app])
    nights = clusters(jds, 0.5)
    short = []; k = 0
    while k < len(nights) and (k < 3 or len(short) < 6):
        short += [app[i] for i in nights[k]]; k += 1
    T0 = float(np.mean([o['jd'] for o in short]))
    step = max(1, int(np.ceil(len(app)/cap))); score_obs = app[::step]
    E = Eph(min(jds.min(), el[0])-5, max(jds.max(), el[0])+5)
    # initial guess from JPL elements, propagated with the full model to T0
    r, v = kep2cart(GM_S, el[2], el[1], *np.radians(el[3:7]))
    y_jpl = np.concatenate([r+E.p(el[0])[0], v+E.v(el[0])[0]])
    y_guess = propagate(E, y_jpl, el[0], [T0])[0]
    y_ref, C_ref, chi_ref, res_ref = lsq(E, y_guess, T0, app)
    w_app = weights(app); rms_ref = float(np.sqrt(np.mean(res_ref**2)))
    if rms_ref > 3.0:
        return dict(name=name, status='referencia nao convergiu', rms_ref=rms_ref, n_app=len(app))
    y_s, C_s, chi_s, _ = lsq(E, y_ref + np.array([1e-8, -1e-8, 1e-8, 1e-10, -1e-10, 1e-10]), T0, short)
    # ensemble (eigen-sampling, robust to ill-conditioning)
    wv, V = np.linalg.eigh(C_s*inflate**2); wv = np.clip(wv, 0, None)
    rng = np.random.default_rng(seed)
    cands = y_s + (V @ (np.sqrt(wv)[:, None]*rng.standard_normal((6, N)))).T
    cands[0] = y_ref
    # contexts for OCF-LOS (light-time from the short-arc nominal's LOS ranges)
    n_s = invariants(y_s[:3]-E.p(T0)[0], y_s[3:]-E.v(T0)[0])[0]
    ctx = []
    for o in score_obs:
        O = E.p(o['jd'])[3]+o['site']; uu = los_vec(o); S = E.p(o['jd'])[0]
        den = n_s@uu; rho = -n_s@(O-S)/(den if abs(den) > 1e-12 else 1e-12)
        ctx.append(dict(o=o, O=O, u=uu, tr=o['jd']-abs(rho)/C_AUD))
    tr = np.array([c['tr'] for c in ctx])
    prop_s = propagate(E, y_s, T0, tr)
    sig = {m: noise_map(E, y_s, T0, ctx, m, prop_s if m == 'V3' else None) for m in ('V1', 'V2', 'V3')}
    w_sc = weights(score_obs)
    # geometry flags
    Xr = propagate(E, y_ref, T0, jds)
    dmin = float(min(np.linalg.norm(Xr[i, :3]-E.p(t)[3]) for i, t in enumerate(jds)))
    nref = invariants(y_ref[:3]-E.p(T0)[0], y_ref[3:]-E.v(T0)[0])[0]
    min_nu = float(min(abs(nref@c['u']) for c in ctx))
    scores = {k: np.full(N, np.inf) for k in ('chi2', 'chi2_2b', 'V1', 'V2', 'V3')}; cpu = {k: 0.0 for k in scores}
    for i in range(N):
        a = time.time()
        try: scores['chi2'][i] = float((w_sc*resid_full(E, cands[i], T0, score_obs)**2).sum())
        except Exception: pass
        cpu['chi2'] += time.time()-a
        a = time.time(); scores['chi2_2b'][i] = chi2_2b(E, cands[i], T0, score_obs, w_sc); cpu['chi2_2b'] += time.time()-a
        for m in ('V1', 'V2'):
            a = time.time(); scores[m][i] = ocf_score(ocf_los(E, cands[i], T0, ctx, m), sig[m]); cpu[m] += time.time()-a
        a = time.time()
        try:
            pr = propagate(E, cands[i], T0, tr); scores['V3'][i] = ocf_score(ocf_los(E, cands[i], T0, ctx, 'V3', pr), sig['V3'])
        except Exception: pass
        cpu['V3'] += time.time()-a
    keep_n = int(round(N*22/500)); out = {}
    ref_top_full = set(np.argsort(scores['chi2'])[:keep_n])
    for k, s in scores.items():
        order = np.argsort(s, kind='stable'); rank = int(np.where(order == 0)[0][0])+1
        fin = np.isfinite(s) & np.isfinite(scores['chi2'])
        out[k] = dict(rank_ref=rank, kept=bool(0 in order[:keep_n]),
                      spearman_vs_chi2=float(spearmanr(s[fin], scores['chi2'][fin]).correlation) if fin.sum() > 10 else None,
                      overlap_full_top=int(len(set(order[:keep_n]) & ref_top_full)), n_inf=int((~np.isfinite(s)).sum()))
    res = dict(name=name, status='ok', n_obs_total=len(obs), n_app=len(app), n_score=len(score_obs), n_short=len(short),
               app_start=float(jds.min()), app_span_d=float(jds.max()-jds.min()), short_span_d=float(max(o['jd'] for o in short)-min(o['jd'] for o in short)),
               rms_ref=rms_ref, dmin_earth_au=dmin, close_approach=dmin < 0.05, min_abs_n_dot_u=min_nu,
               cpu_s=cpu, results=out, wall_s=time.time()-t_start)
    log(f"{name}: app={len(app)} score={len(score_obs)} short={len(short)} dmin={dmin:.4f} rms_ref={rms_ref:.2f} "
        + ' '.join(f"{k}:#{v['rank_ref']}{'K' if v['kept'] else '-'}" for k, v in out.items()) + f"  ({res['wall_s']:.0f}s)")
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json'))
    names = sys.argv[1:] if len(sys.argv) > 1 else list(els)
    resf = os.environ.get('RESF', 'bench_results.json')
    done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in names:
        if nm in done: continue
        try:
            r = run_object(nm, f'../raw/{nm}.rwo', els[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}'); print(nm, r['status'], flush=True)
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
