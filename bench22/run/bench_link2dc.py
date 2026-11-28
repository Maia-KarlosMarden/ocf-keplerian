"""K10d: Link2 roots refined by two-body least squares. Protocol: prereg2.md."""
import json, os, sys, time
import numpy as np
from scipy.optimize import least_squares
import bench as B, full as F
from bench_kint import night_attr, kepler, uvec, MU
from link2 import link2
import bench_link2 as L
C_AUD = B.C_AUD

def prep(obs, E, nmax=24):
    if len(obs) > nmax: obs = [obs[i] for i in np.unique(np.linspace(0, len(obs)-1, nmax).astype(int))]
    P = []
    for o in obs:
        t = o['jd']; O = E.p(t)[3]+o['site']; S = E.p(t)[0]
        ao = np.radians(o['ra']-o['ra_bias']/3600/np.cos(np.radians(o['dec']))); do = np.radians(o['dec']-o['de_bias']/3600)
        P.append((t, O, S, ao, do, o['ra_rms'], o['de_rms']))
    return P

def resid(x, t_ep, P):
    r0, v0 = x[:3], x[3:]; out = []
    for t, O, S, ao, do, sa, sd in P:
        tau = 0.0
        for _ in range(2):
            rn, _ = kepler(r0, v0, t-tau-t_ep); d = rn+S-O; tau = np.linalg.norm(d)/C_AUD
        a, de = np.arctan2(d[1], d[0]), np.arcsin(d[2]/np.linalg.norm(d))
        da = (a-ao+np.pi) % (2*np.pi)-np.pi
        out += [da*np.cos(de)*206265/sa, (de-do)*206265/sd]
    return np.array(out)

def refine(r2, v2, t_ep, P):
    x0 = np.concatenate([r2, v2]); sc = np.concatenate([[0.01*np.linalg.norm(r2)]*3, [0.01*np.linalg.norm(v2)]*3])
    s = least_squares(resid, x0, args=(t_ep, P), method='lm', x_scale=sc, max_nfev=25)
    return s.x[:3], s.x[3:], float(np.sqrt(np.mean(s.fun**2)))

def run_object(name, el, ref, log=print):
    t_start = time.time()
    obs = B.parse(f'../raw/{name}.rwo')
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app]); nights = B.clusters(jds, 0.5)
    T0 = float(np.mean(jds[:max(6, len(jds)//10)])); E = F.EphX(min(jds.min(), el[0], ref['T0'])-2)
    pg = np.array(ref['p']); Tg = ref['T0']
    y_glob = F.dense(E, pg, Tg, min(Tg, T0)-1, max(Tg, T0)+1)(T0)[0]; dn = F.dense(E, y_glob, T0, jds.min()-1, jds.max()+1)
    nts = []
    for idx in nights:
        codes = {}
        for k in idx: codes.setdefault(app[k]['code'], []).append(k)
        for gi in codes.values():
            if len(gi) < 3: continue
            ob = [app[i] for i in sorted(gi, key=lambda i: jds[i])]
            if ob[-1]['jd']-ob[0]['jd'] > 0.25: continue
            try: nt = night_attr(E, ob); nt['ob'] = ob; nt['span'] = ob[-1]['jd']-ob[0]['jd']; nts.append(nt)
            except Exception: pass
    nts.sort(key=lambda n: n['ta'])
    rng = np.random.default_rng(1); res = dict(name=name, n_nights=len(nts), pairs=[])
    for w, (lo, hi) in L.WINDOWS.items():
        prs = [(i, j) for i in range(len(nts)) for j in range(i+1, len(nts)) if lo < nts[j]['ta']-nts[i]['ta'] <= hi]
        if len(prs) > L.NP: prs = [prs[k] for k in sorted(rng.choice(len(prs), L.NP, replace=False))]
        if w == 'C': continue
        for i, j in prs:
            n1, n2 = nts[i], nts[j]
            try:
                q1, qd1 = n1['O']-n1['S'], n1['Od']-n1['Sd']; q2, qd2 = n2['O']-n2['S'], n2['Od']-n2['Sd']
                sols, diag = link2(q1, qd1, n1['att'], q2, qd2, n2['att'])
                u1, du1 = uvec(*n1['att']); u2, du2 = uvec(*n2['att'])
                Ofun = lambda t: E.p(t)[3]+L.rotz(n2['O']-E.p(n2['ta'])[3], L.OM*(t-n2['ta']))
                _, rho_ref = L.truth_dir(E, dn, Ofun, n2['ta']); r_ref, v_ref = L.ref_helio(E, dn, n2['ta']-rho_ref/C_AUD)
                P = prep(n1['ob']+n2['ob'], E); cands = []; t0 = time.time()
                for s in sols:
                    if s['rho1'] <= 0 or s['rho2'] <= 0: continue
                    r1 = q1+s['rho1']*u1; v1 = qd1+s['rhod1']*u1+s['rho1']*du1
                    r2 = q2+s['rho2']*u2; v2 = qd2+s['rhod2']*u2+s['rho2']*du2
                    if not (0.5*v1@v1-MU/np.linalg.norm(r1) < 0 and 0.5*v2@v2-MU/np.linalg.norm(r2) < 0): continue
                    t_ep = n2['ta']-s['rho2']/C_AUD
                    er0 = np.linalg.norm(r2-r_ref)/rho_ref; ev0 = np.linalg.norm(v2-v_ref)/np.linalg.norm(v_ref)
                    try: rr, vv, rms = refine(r2, v2, t_ep, P)
                    except Exception: continue
                    cands.append(dict(er0=float(er0), ev0=float(ev0), er=float(np.linalg.norm(rr-r_ref)/rho_ref), ev=float(np.linalg.norm(vv-v_ref)/np.linalg.norm(v_ref)), rms=rms))
                r = dict(n_valid=len(cands), t_dc=time.time()-t0, cands=cands)
                r['rec_before'] = any(c['er0'] <= .1 and c['ev0'] <= .1 for c in cands); r['rec_after'] = any(c['er'] <= .1 and c['ev'] <= .1 for c in cands)
                if cands:
                    b = min(cands, key=lambda c: c['rms']); r['best_after'] = bool(b['er'] <= .1 and b['ev'] <= .1); r['best_er'] = b['er']; r['best_rms'] = b['rms']
            except Exception as ex:
                r = dict(error=f'{type(ex).__name__}: {ex}')
            r.update(window=w, gap=float(n2['ta']-n1['ta'])); res['pairs'].append(r)
    res['wall_s'] = time.time()-t_start
    p = [x for x in res['pairs'] if 'error' not in x]
    log(f"{name}: pairs={len(p)} before={sum(x['rec_before'] for x in p)} after={sum(x['rec_after'] for x in p)} wall={res['wall_s']:.0f}s")
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json')); refs = json.load(open('refs_all.json'))
    resf = os.environ.get('RESF', 'bench_link2dc.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        try: r = run_object(nm, els[nm], refs[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
