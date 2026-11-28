"""
K6b: K6 repeated with the full noise model (protocol in the paper, section 6, written before the run).
Force model: planets + Ceres/Pallas/Vesta/Hygiea + Earth J2 in the full chi2 and V3 propagation.
Reference #0 = global fit (all optical any year + radar, refs.json); reference #N = apparition-only fit, full force model.
Everything else as bench.py (apparition, 3-night short arc, 500 candidates at 5 sigma, thinning 300, top 22/500).
"""
import json, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
import bench as B
import full as F          # patches B.GMS with the four massive asteroids

LIMIT = float(os.environ.get('LIMIT', '0'))   # seconds per propagation; 0 = off (used only for Duende, declared)
GUARD = {'on': False}

def _prop_unique(E, y0, T0, times, rtol):
    order = np.argsort(times); out = np.empty((len(times), 6)); base = F.rhs_full(E, 0.0); t_in = time.time()
    def rhs(t, y):
        if GUARD['on'] and LIMIT and time.time()-t_in > LIMIT: raise TimeoutError('propagation limit')
        return base(t, y)
    for sgn in (-1, 1):
        m = (times[order] < T0) if sgn < 0 else (times[order] >= T0)
        te = times[order][m]
        if len(te) == 0: continue
        te = te[::-1] if sgn < 0 else te
        s = solve_ivp(rhs, (T0, te[-1]), y0, method='DOP853', rtol=rtol, atol=1e-15, t_eval=te)
        if s.status != 0 or s.y.shape[1] != len(te): raise RuntimeError('integration failed')
        out[order[m]] = (s.y.T[::-1] if sgn < 0 else s.y.T)
    return out
B._propagate_unique = _prop_unique

def run_object(name, el, ref, N=500, inflate=5.0, cap=300, seed=1, log=print):
    t_start = time.time()
    obs = B.parse(f'../raw/{name}.rwo')
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app])
    nights = B.clusters(jds, 0.5); short = []; k = 0
    while k < len(nights) and (k < 3 or len(short) < 6):
        short += [app[i] for i in nights[k]]; k += 1
    T0 = float(np.mean([o['jd'] for o in short]))
    step = max(1, int(np.ceil(len(app)/cap))); score_obs = app[::step]
    E = F.EphX(min(jds.min(), el[0], ref['T0'])-2)
    pg = np.array(ref['p']); Tg = ref['T0']
    y_glob = F.dense(E, pg, Tg, min(Tg, T0)-1, max(Tg, T0)+1)(T0)[0]
    y_app, C_app, chi_a, res_app = B.lsq(E, y_glob, T0, app)
    rms_app = float(np.sqrt(np.mean(res_app**2)))
    y_s, C_s, chi_s, _ = B.lsq(E, y_glob + np.array([1e-8, -1e-8, 1e-8, 1e-10, -1e-10, 1e-10]), T0, short)
    wv, V = np.linalg.eigh(C_s*inflate**2); wv = np.clip(wv, 0, None)
    rng = np.random.default_rng(seed)
    cands = y_s + (V @ (np.sqrt(wv)[:, None]*rng.standard_normal((6, N)))).T
    cands[0] = y_glob; cands = np.vstack([cands, y_app[None, :]])        # index N = apparition-only reference
    n_s = B.invariants(y_s[:3]-E.p(T0)[0], y_s[3:]-E.v(T0)[0])[0]
    ctx = []
    for o in score_obs:
        O = E.p(o['jd'])[3]+o['site']; uu = B.los_vec(o); S = E.p(o['jd'])[0]
        den = n_s@uu; rho = -n_s@(O-S)/(den if abs(den) > 1e-12 else 1e-12)
        ctx.append(dict(o=o, O=O, u=uu, tr=o['jd']-abs(rho)/B.C_AUD))
    tr = np.array([c['tr'] for c in ctx]); prop_s = B.propagate(E, y_s, T0, tr)
    sig = {m: B.noise_map(E, y_s, T0, ctx, m, prop_s if m == 'V3' else None) for m in ('V1', 'V2', 'V3')}
    w_sc = B.weights(score_obs)
    Xr = B.propagate(E, y_glob, T0, jds)
    dmin = float(min(np.linalg.norm(Xr[i, :3]-E.p(t)[3]) for i, t in enumerate(jds)))
    nref = B.invariants(y_glob[:3]-E.p(T0)[0], y_glob[3:]-E.v(T0)[0])[0]
    min_nu = float(min(abs(nref@c['u']) for c in ctx))
    GUARD['on'] = True
    M = N+1; scores = {k: np.full(M, np.inf) for k in ('chi2', 'chi2_2b', 'V1', 'V2', 'V3')}; cpu = {k: 0.0 for k in scores}
    for i in range(M):
        a = time.time()
        try: scores['chi2'][i] = float((w_sc*B.resid_full(E, cands[i], T0, score_obs)**2).sum())
        except Exception: pass
        cpu['chi2'] += time.time()-a
        a = time.time(); scores['chi2_2b'][i] = B.chi2_2b(E, cands[i], T0, score_obs, w_sc); cpu['chi2_2b'] += time.time()-a
        for m in ('V1', 'V2'):
            a = time.time(); scores[m][i] = B.ocf_score(B.ocf_los(E, cands[i], T0, ctx, m), sig[m]); cpu[m] += time.time()-a
        a = time.time()
        try:
            pr = B.propagate(E, cands[i], T0, tr); scores['V3'][i] = B.ocf_score(B.ocf_los(E, cands[i], T0, ctx, 'V3', pr), sig['V3'])
        except Exception: pass
        cpu['V3'] += time.time()-a
    keep_n = int(round(N*22/500)); out = {'glob': {}, 'app': {}}
    for tag, ridx, pool in (('glob', 0, np.arange(0, N)), ('app', N, np.arange(1, N+1))):
        top_full = set(pool[np.argsort(scores['chi2'][pool])[:keep_n]])
        for k, s in scores.items():
            sp = s[pool]; order = pool[np.argsort(sp, kind='stable')]; rank = int(np.where(order == ridx)[0][0])+1
            fin = np.isfinite(sp) & np.isfinite(scores['chi2'][pool])
            out[tag][k] = dict(rank_ref=rank, kept=bool(ridx in order[:keep_n]),
                spearman_vs_chi2=float(spearmanr(sp[fin], scores['chi2'][pool][fin]).correlation) if fin.sum() > 10 else None,
                overlap_full_top=int(len(set(order[:keep_n]) & top_full)), n_inf=int((~np.isfinite(sp)).sum()))
    res = dict(name=name, status='ok', n_obs_total=len(obs), n_app=len(app), n_score=len(score_obs), n_short=len(short),
               rms_app=rms_app, rms_glob_opt=ref['rms_opt'], n_rad=ref['n_rad'], dmin_earth_au=dmin, close_approach=dmin < 0.05,
               min_abs_n_dot_u=min_nu, cpu_s=cpu, results=out, wall_s=time.time()-t_start)
    log(f"{name}: app={len(app)} short={len(short)} dmin={dmin:.4f} rms_app={rms_app:.2f} | glob " +
        ' '.join(f"{k}:#{v['rank_ref']}{'K' if v['kept'] else '-'}" for k, v in out['glob'].items()) + ' | app ' +
        ' '.join(f"{k}:#{v['rank_ref']}{'K' if v['kept'] else '-'}" for k, v in out['app'].items()) + f"  ({res['wall_s']:.0f}s)")
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json')); refs = {}
    for f in ('refs_all.json', 'refsA.json', 'refsB.json', 'refs.json'):
        if os.path.exists(f): refs.update(json.load(open(f)))
    resf = os.environ.get('RESF', 'bench_full.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        if nm not in refs or 'p' not in refs[nm]: print(nm, 'sem referencia', flush=True); continue
        try: r = run_object(nm, els[nm], refs[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
