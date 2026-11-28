"""
K10: real Link2 (link2.py) on the 22-NEA bench. Protocol: prereg_link2.md (written before the first real-data run).
Pairs of nightly tracklets (>=3 obs), gap windows A (0.4,5], B (5,20], C (20,60] d, <=8 random pairs per window (seed 1).
Modes: real attributables / perfect attributables (computed exactly from the full-force reference).
"""
import json, os, sys, time
import numpy as np
import bench as B
import full as F
from bench_kint import night_attr, kepler, uvec, MU
from link2 import link2

C_AUD = B.C_AUD; OM = 2*np.pi*1.00273781191135448
WINDOWS = {'A': (0.4, 5.0), 'B': (5.0, 20.0), 'C': (20.0, 60.0)}
NP = int(os.environ.get('NPAIR', 8))

def quad_att(ob, ta):
    """EXPLORATORY (added after the first smoke test): weighted quadratic fit, attributable = value and slope at the mean epoch."""
    jd = np.array([o['jd'] for o in ob]); dt = jd-ta
    ra = np.unwrap(np.radians([o['ra'] - o['ra_bias']/3600/np.cos(np.radians(o['dec'])) for o in ob]))
    de = np.radians([o['dec'] - o['de_bias']/3600 for o in ob])
    sa = np.array([o['ra_rms']/206265/np.cos(np.radians(o['dec'])) for o in ob]); sd = np.array([o['de_rms']/206265 for o in ob])
    A = np.vstack([np.ones_like(dt), dt, dt**2]).T
    def fit(y, s):
        W = 1/s**2; return np.linalg.solve(A.T@(A*W[:, None]), A.T@(W*y))
    a = fit(ra, sa); d = fit(de, sd)
    return np.array([a[0] % (2*np.pi), d[0], a[1], d[1]])

def rotz(v, ang):
    c, s = np.cos(ang), np.sin(ang); return np.array([c*v[0]-s*v[1], s*v[0]+c*v[1], v[2]])

def ref_helio(E, dn, t):
    y = dn(t)[0]; return y[:3]-E.p(t)[0], y[3:]-E.v(t)[0]

def truth_dir(E, dn, Ofun, t):
    tau = 0.0
    for _ in range(4):
        d = dn(t-tau)[0][:3]-Ofun(t); tau = np.linalg.norm(d)/C_AUD
    return d/np.linalg.norm(d), np.linalg.norm(d)

def perfect_att(E, dn, nt, h=0.01):
    site = nt['O']-E.p(nt['ta'])[3]; ta = nt['ta']
    Ofun = lambda t: E.p(t)[3]+rotz(site, OM*(t-ta))
    ang = []
    for s in (-h, 0.0, h):
        u, _ = truth_dir(E, dn, Ofun, ta+s); ang.append((np.arctan2(u[1], u[0]), np.arcsin(u[2])))
    a = np.unwrap([x[0] for x in ang]); d = [x[1] for x in ang]
    return np.array([a[1] % (2*np.pi), d[1], (a[2]-a[0])/(2*h), (d[2]-d[0])/(2*h)])

def pred_rms(E, r0, v0, t_ep, obs):
    res = []; res_as = []
    for o in obs:
        t = o['jd']; O = E.p(t)[3]+o['site']; tau = 0.0
        for _ in range(3):
            te = t-tau; rn, _ = kepler(r0, v0, te-t_ep); d = rn+E.p(te)[0]-O; tau = np.linalg.norm(d)/C_AUD
        a, de = np.arctan2(d[1], d[0]), np.arcsin(d[2]/np.linalg.norm(d))
        ao = np.radians(o['ra']-o['ra_bias']/3600/np.cos(np.radians(o['dec']))); do = np.radians(o['dec']-o['de_bias']/3600)
        da = (a-ao+np.pi) % (2*np.pi)-np.pi
        dx, dy = da*np.cos(de)*206265, (de-do)*206265
        res.append(0.5*((dx/o['ra_rms'])**2+(dy/o['de_rms'])**2)); res_as.append(0.5*(dx**2+dy**2))
    return float(np.sqrt(np.mean(res))), float(np.sqrt(np.mean(res_as)))

def eval_pair(E, dn, n1, n2, A1, A2, mode):
    q1, qd1 = n1['O']-n1['S'], n1['Od']-n1['Sd']; q2, qd2 = n2['O']-n2['S'], n2['Od']-n2['Sd']
    t0 = time.time(); sols, diag = link2(q1, qd1, A1, q2, qd2, A2); tl = time.time()-t0
    u1, du1 = uvec(*A1); u2, du2 = uvec(*A2)
    # truth at t2 - rho2/c
    Ofun = lambda t: E.p(t)[3]+rotz(n2['O']-E.p(n2['ta'])[3], OM*(t-n2['ta']))
    _, rho_ref = truth_dir(E, dn, Ofun, n2['ta']); te = n2['ta']-rho_ref/C_AUD
    r_ref, v_ref = ref_helio(E, dn, te)
    out = dict(n_real=len(sols), matched=diag.get('matched', 0), t_link2=tl, cands=[])
    for s in sols:
        if s['rho1'] <= 0 or s['rho2'] <= 0: continue
        r1 = q1+s['rho1']*u1; v1 = qd1+s['rhod1']*u1+s['rho1']*du1
        r2 = q2+s['rho2']*u2; v2 = qd2+s['rhod2']*u2+s['rho2']*du2
        e1 = 0.5*v1@v1-MU/np.linalg.norm(r1); e2 = 0.5*v2@v2-MU/np.linalg.norm(r2)
        if not (e1 < 0 and e2 < 0): continue
        try: rms_n, rms_as = pred_rms(E, r2, v2, n2['ta']-s['rho2']/C_AUD, n1['ob']+n2['ob'])
        except Exception: continue
        out['cands'].append(dict(rho1=s['rho1'], rho2=s['rho2'], er=float(np.linalg.norm(r2-r_ref)/rho_ref),
                                 ev=float(np.linalg.norm(v2-v_ref)/np.linalg.norm(v_ref)), rms_n=rms_n, rms_as=rms_as,
                                 a=float(1/(2/np.linalg.norm(r2)-v2@v2/MU))))
    c = out['cands']; out['n_valid'] = len(c)
    out['rho2_ref'] = float(rho_ref)
    out['rec_loose'] = any(x['er'] <= 0.10 and x['ev'] <= 0.10 for x in c)
    out['rec_tight'] = any(x['er'] <= 0.02 and x['ev'] <= 0.02 for x in c)
    if c:
        b = min(c, key=lambda x: x['rms_n']); out['best_rms_n'] = b['rms_n']; out['best_er'] = b['er']; out['best_ev'] = b['ev']
        out['best_loose'] = bool(b['er'] <= 0.10 and b['ev'] <= 0.10)
        out['er_min'] = min(x['er'] for x in c)
    return out

def run_object(name, el, ref, log=print):
    t_start = time.time()
    obs = B.parse(f'../raw/{name}.rwo')
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app])
    nights = B.clusters(jds, 0.5)
    T0 = float(np.mean(jds[:max(6, len(jds)//10)]))
    E = F.EphX(min(jds.min(), el[0], ref['T0'])-2)
    pg = np.array(ref['p']); Tg = ref['T0']
    y_glob = F.dense(E, pg, Tg, min(Tg, T0)-1, max(Tg, T0)+1)(T0)[0]
    dn = F.dense(E, y_glob, T0, jds.min()-1, jds.max()+1)
    def build(split_site):
        out = []
        for idx in nights:
            groups = [idx]
            if split_site:
                codes = {}
                for k in idx: codes.setdefault(app[k]['code'], []).append(k)
                groups = list(codes.values())
            for gidx in groups:
                if len(gidx) < 3: continue
                ob = [app[i] for i in sorted(gidx, key=lambda i: jds[i])]
                if split_site and ob[-1]['jd']-ob[0]['jd'] > 0.25: continue   # exploratory tracklet definition: single site, span <= 6 h
                try: nt = night_attr(E, ob); nt['ob'] = ob; nt['span'] = ob[-1]['jd']-ob[0]['jd']; out.append(nt)
                except Exception: pass
        out.sort(key=lambda n: n['ta']); return out
    sets = {'reg': (build(False), ('real', 'perfect')), 'ss': (build(True), ('lin_ss', 'quad_ss'))}
    res = dict(name=name, n_nights={k: len(v[0]) for k, v in sets.items()}, n_multisite=sum(len({o['code'] for o in nt['ob']}) > 1 for nt in sets['reg'][0]), pairs=[])
    for sname, (nts, modes) in sets.items():
        rng = np.random.default_rng(1)
        for w, (lo, hi) in WINDOWS.items():
            prs = [(i, j) for i in range(len(nts)) for j in range(i+1, len(nts)) if lo < nts[j]['ta']-nts[i]['ta'] <= hi]
            if len(prs) > NP: prs = [prs[k] for k in sorted(rng.choice(len(prs), NP, replace=False))]
            for i, j in prs:
                n1, n2 = nts[i], nts[j]
                for mode in modes:
                    try:
                        if mode in ('real', 'lin_ss'): A1, A2 = n1['att'], n2['att']
                        elif mode == 'quad_ss':
                            A1 = quad_att(n1['ob'], n1['ta']) if n1['n'] >= 5 else n1['att']; A2 = quad_att(n2['ob'], n2['ta']) if n2['n'] >= 5 else n2['att']
                        else: A1, A2 = perfect_att(E, dn, n1), perfect_att(E, dn, n2)
                        r = eval_pair(E, dn, n1, n2, A1, A2, mode)
                    except Exception as ex:
                        r = dict(error=f'{type(ex).__name__}: {ex}')
                    r.update(window=w, mode=mode, gap=float(n2['ta']-n1['ta']), nobs=(n1['n'], n2['n']), span=(n1['span'], n2['span'])); res['pairs'].append(r)
    res['wall_s'] = time.time()-t_start
    def frac(mode, wins):
        p = [x for x in res['pairs'] if x['mode'] == mode and x['window'] in wins and 'error' not in x]
        return (sum(x['rec_loose'] for x in p), len(p))
    log(f"{name}: nights={res['n_nights']} multisite={res['n_multisite']} AB rec: real={frac('real','AB')} lin_ss={frac('lin_ss','AB')} quad_ss={frac('quad_ss','AB')} perfect={frac('perfect','AB')} wall={res['wall_s']:.0f}s")
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json')); refs = json.load(open('refs_all.json'))
    resf = os.environ.get('RESF', 'bench_link2.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        try: r = run_object(nm, els[nm], refs[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
