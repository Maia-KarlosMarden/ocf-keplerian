"""
K9: Keplerian-integral consistency score (Gronchi-type family) on the K6b ensemble. Protocol in the paper, section 6.4.
Per night (>=2 obs): attributable (a,d,ad,dd) + covariance; free (rho, rhodot); candidate integrals c0, L0 (two-body, no propagation).
night score = min_{rho,rhodot} whitened |(c0,L0) - (c,L)(a,d,ad,dd,rho,rhodot)|^2 ; candidate score = sum over nights.
Whitening: J Sigma_a J^T + kappa^2 diag(|c0|^2 I3, I3).
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import least_squares
import bench as B
import full as F
import bench_full as BF      # same ensemble code path / patches

MU = B.GM_S
KAPPAS = (1e-3,)   # exploratory rerun: primary kappa only

def stumpff(z):
    if z > 1e-8:
        s = np.sqrt(z); return (1-np.cos(s))/z, (s-np.sin(s))/s**3
    if z < -1e-8:
        s = np.sqrt(-z); return (np.cosh(s)-1)/(-z), (np.sinh(s)-s)/s**3
    return 0.5-z/24, 1/6-z/120

def kepler(r0, v0, dt, mu=MU):
    r0n = np.linalg.norm(r0); vr0 = r0@v0/r0n; alpha = 2/r0n - v0@v0/mu; sm = np.sqrt(mu)
    chi = sm*abs(alpha)*dt if abs(alpha) > 1e-10 else sm*dt/r0n
    for _ in range(60):
        z = alpha*chi*chi; C, S = stumpff(z)
        Fv = r0n*vr0/sm*chi*chi*C + (1-alpha*r0n)*chi**3*S + r0n*chi - sm*dt
        dF = r0n*vr0/sm*chi*(1-z*S) + (1-alpha*r0n)*chi*chi*C + r0n
        d = Fv/dF; chi -= d
        if abs(d) < 1e-12*max(1.0, abs(chi)): break
    z = alpha*chi*chi; C, S = stumpff(z)
    f = 1-chi*chi/r0n*C; g = dt-chi**3/sm*S
    r = f*r0+g*v0; rn = np.linalg.norm(r)
    fd = sm/(rn*r0n)*(z*S-1)*chi; gd = 1-chi*chi/rn*C
    return r, fd*r0+gd*v0

def uvec(a, d, ad, dd):
    ca, sa, cd, sd = np.cos(a), np.sin(a), np.cos(d), np.sin(d)
    return (np.array([cd*ca, cd*sa, sd]),
            np.array([-sd*ca*dd - cd*sa*ad, -sd*sa*dd + cd*ca*ad, cd*dd]))

def cL(r, v):
    c = np.cross(r, v); return c, np.cross(v, c)/MU - r/np.linalg.norm(r)

def night_attr(E, ob):
    jd = np.array([o['jd'] for o in ob]); ta = jd.mean(); dt = jd-ta
    ra = np.unwrap(np.radians([o['ra'] - o['ra_bias']/3600/np.cos(np.radians(o['dec'])) for o in ob]))
    de = np.radians([o['dec'] - o['de_bias']/3600 for o in ob])
    sa = np.array([o['ra_rms']/206265/np.cos(np.radians(o['dec'])) for o in ob]); sd = np.array([o['de_rms']/206265 for o in ob])
    A = np.vstack([np.ones_like(dt), dt]).T
    def fit(y, s):
        W = 1/s**2; N = A.T@(A*W[:, None]); b = np.linalg.solve(N, A.T@(W*y)); return b, np.linalg.inv(N)
    (a0, a1), Ca = fit(ra, sa); (d0, d1), Cd = fit(de, sd)
    cov = np.zeros((4, 4)); cov[0, 0], cov[0, 2], cov[2, 0], cov[2, 2] = Ca[0, 0], Ca[0, 1], Ca[1, 0], Ca[1, 1]
    cov[1, 1], cov[1, 3], cov[3, 1], cov[3, 3] = Cd[0, 0], Cd[0, 1], Cd[1, 0], Cd[1, 1]
    k = int(np.argmin(np.abs(dt))); OM = 2*np.pi*1.00273781191135448
    ang = OM*(ta-ob[k]['jd']); c_, s_ = np.cos(ang), np.sin(ang); st0 = ob[k]['site']
    site = np.array([c_*st0[0]-s_*st0[1], s_*st0[0]+c_*st0[1], st0[2]])
    O = E.p(ta)[3]+site; Od = E.v(ta)[3]+np.cross([0, 0, OM], site)
    return dict(ta=ta, att=np.array([a0, d0, a1, d1]), cov=cov, O=O, Od=Od, S=E.p(ta)[0], Sd=E.v(ta)[0], n=len(ob))

def state(nt, att, rho, rhod):
    u, du = uvec(*att)
    return nt['O']+rho*u-nt['S'], nt['Od']+rhod*u+rho*du-nt['Sd']

def whiten(nt, rho, rhod, c0n, kappa):
    J = np.zeros((6, 4)); h = 1e-7
    for j in range(4):
        ap, am = nt['att'].copy(), nt['att'].copy(); ap[j] += h; am[j] -= h
        cp, Lp = cL(*state(nt, ap, rho, rhod)); cm, Lm = cL(*state(nt, am, rho, rhod))
        J[:, j] = (np.concatenate([cp, Lp])-np.concatenate([cm, Lm]))/(2*h)
    Sg = J@nt['cov']@J.T + kappa**2*np.diag([c0n**2]*3+[1.0]*3)
    lam, Q = np.linalg.eigh(Sg); return (Q/np.sqrt(lam)).T

def night_score(nt, Mw, c0, L0, x0):
    f0 = np.concatenate([c0, L0])
    def res(x):
        if x[0] <= 0: return np.full(6, 1e6)
        c, L = cL(*state(nt, nt['att'], x[0], x[1])); return Mw@(f0-np.concatenate([c, L]))
    sol = least_squares(res, x0, method='lm', x_scale=[max(abs(x0[0]), 1e-3), max(abs(x0[1]), 1e-4)], xtol=1e-10, ftol=1e-10, max_nfev=60)
    return float(sol.fun@sol.fun)

def run_object(name, el, ref, N=int(os.environ.get('NCAND', 500)), inflate=5.0, seed=1, log=print):
    t_start = time.time()
    obs = B.parse(f'../raw/{name}.rwo')
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app])
    nights = B.clusters(jds, 0.5); short = []; k = 0
    while k < len(nights) and (k < 3 or len(short) < 6):
        short += [app[i] for i in nights[k]]; k += 1
    T0 = float(np.mean([o['jd'] for o in short]))
    E = F.EphX(min(jds.min(), el[0], ref['T0'])-2)
    pg = np.array(ref['p']); Tg = ref['T0']
    y_glob = F.dense(E, pg, Tg, min(Tg, T0)-1, max(Tg, T0)+1)(T0)[0]
    y_s, C_s, chi_s, _ = B.lsq(E, y_glob + np.array([1e-8, -1e-8, 1e-8, 1e-10, -1e-10, 1e-10]), T0, short)
    wv, V = np.linalg.eigh(C_s*inflate**2); wv = np.clip(wv, 0, None)
    rng = np.random.default_rng(seed)
    cands = y_s + (V @ (np.sqrt(wv)[:, None]*rng.standard_normal((6, N)))).T
    cands[0] = y_glob
    y_app, _, _, _ = B.lsq(E, y_glob, T0, app); cands = np.vstack([cands, y_app[None, :]])   # index N = apparition-only reference (exploratory)
    Sg0, Sd0 = E.p(T0)[0], E.v(T0)[0]
    # night attributables (nights with >= 2 obs)
    nts = []
    for idx in nights:
        if len(idx) < 2: continue
        try: nts.append(night_attr(E, [app[i] for i in sorted(idx, key=lambda i: jds[i])]))
        except Exception: pass
    # nominal (rho, rhodot) per night from the short-arc nominal orbit, for the whitening Jacobian
    r_s, v_s = y_s[:3]-Sg0, y_s[3:]-Sd0; c0n = np.linalg.norm(np.cross(r_s, v_s))
    for nt in nts:
        rn, vn = kepler(r_s, v_s, nt['ta']-T0); rb = rn+nt['S']; vb = vn+nt['Sd']
        d = rb-nt['O']; rho = np.linalg.norm(d); u, _ = uvec(*nt['att']); rhod = u@(vb-nt['Od'])
        nt['nom'] = (rho, rhod)
    dn = F.dense(E, y_glob, T0, jds.min()-1, jds.max()+1)
    dmin = float(min(np.linalg.norm(dn(jj)[0][:3]-E.p(jj)[3]) for jj in jds[::max(1, len(jds)//40)]))
    out = {}
    for kappa in KAPPAS:
        Mw = [whiten(nt, *nt['nom'], c0n, kappa) for nt in nts]
        sc = np.full(N+1, np.inf); t0 = time.time()
        for i in range(N+1):
            r0, v0 = cands[i][:3]-Sg0, cands[i][3:]-Sd0; c0, L0 = cL(r0, v0); tot = 0.0
            for nt, M in zip(nts, Mw):
                try:
                    rn, vn = kepler(r0, v0, nt['ta']-T0); d = rn+nt['S']-nt['O']; u, _ = uvec(*nt['att'])
                    x0 = (float(np.linalg.norm(d)), float(u@(vn+nt['Sd']-nt['Od'])))
                    tot += night_score(nt, M, c0, L0, x0)
                except Exception: tot = np.inf; break
            sc[i] = tot
        cpu = time.time()-t0; keep_n = max(1, int(round(N*22/500))); rr = {}
        for tag, ridx, pool in (('glob', 0, np.arange(0, N)), ('app', N, np.arange(1, N+1))):
            order = pool[np.argsort(sc[pool], kind='stable')]; rank = int(np.where(order == ridx)[0][0])+1
            rr[tag] = dict(rank_ref=rank, kept=bool(ridx in order[:keep_n]))
        out[str(kappa)] = dict(results=rr, cpu_s=cpu, n_inf=int((~np.isfinite(sc)).sum()), scores=[float(x) for x in sc])
    res = dict(name=name, status='ok', n_nights=len(nts), dmin_earth_au=dmin, close_approach=dmin < 0.05, results=out, wall_s=time.time()-t_start)
    log(f"{name}: nights={len(nts)} dmin={dmin:.4f} | " + ' '.join(f"k={k}: glob #{v['results']['glob']['rank_ref']}{'K' if v['results']['glob']['kept'] else '-'} app #{v['results']['app']['rank_ref']}{'K' if v['results']['app']['kept'] else '-'} ({v['cpu_s']:.0f}s)" for k, v in out.items()))
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json')); refs = json.load(open('refs_all.json'))
    resf = os.environ.get('RESF', 'bench_kint.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        try: r = run_object(nm, els[nm], refs[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
