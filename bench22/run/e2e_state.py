"""
K11b: state check (protocol in prereg_e2e_state.md). Based on e2e_cost.py.
End-to-end cost check (added after referee report): time of the downstream canonical fit (damped Gauss-Newton, B.lsq,
same thinned scoring set as K6b) started from candidates of the K6b ensemble, to compare
(a) fit all 500 candidates against (b) score all 500 with a filter and fit only the top 22.
Same ensemble as bench_full.py (seed 1). Timing sample: NFIT random candidates per object (rng seed 7).
Usage: NFIT=10 python3 e2e_cost.py NAME [NAME ...]   -> e2e_state.json (RESF to override)
"""
import json, os, sys, time, signal
import numpy as np
import bench as B
import full as F
NFIT = int(os.environ.get('NFIT', '10')); BUDGET = float(os.environ.get('BUDGET', '400'))

def one(name, el, ref, N=500, inflate=5.0, cap=300, seed=1):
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
    y_s, C_s, chi_s, _ = B.lsq(E, y_glob + np.array([1e-8, -1e-8, 1e-8, 1e-10, -1e-10, 1e-10]), T0, short)
    wv, V = np.linalg.eigh(C_s*inflate**2); wv = np.clip(wv, 0, None)
    rng = np.random.default_rng(seed)
    cands = y_s + (V @ (np.sqrt(wv)[:, None]*rng.standard_normal((6, N)))).T
    cands[0] = y_glob
    w = B.weights(score_obs)
    chi_ref = float((w*B.resid_full(E, y_glob, T0, score_obs)**2).sum())
    y_fit_ref = B.lsq(E, y_glob, T0, score_obs)[0]
    sun = E.p(T0)[0]; vsun = E.v(T0)[0]
    rr = float(np.linalg.norm(y_fit_ref[:3]-sun)); vv = float(np.linalg.norm(y_fit_ref[3:]-vsun))
    pick = np.random.default_rng(7).choice(np.arange(1, N), size=NFIT, replace=False)
    t = []; chi = []; perr = []; verr = []; t0 = time.time()
    for i in pick:
        a = time.time()
        signal.signal(signal.SIGALRM, lambda *x: (_ for _ in ()).throw(TimeoutError('fit limit')))
        signal.alarm(int(os.environ.get('FITLIM', '90')))
        try:
            p, C, c, r = B.lsq(E, cands[i], T0, score_obs); chi.append(float(c)); perr.append(float(np.linalg.norm(p[:3]-y_fit_ref[:3])/rr)); verr.append(float(np.linalg.norm(p[3:]-y_fit_ref[3:])/vv))
        except Exception:
            chi.append(float('nan')); perr.append(float('nan')); verr.append(float('nan'))
        signal.alarm(0)
        t.append(time.time()-a)
        if time.time()-t0 > BUDGET: break
    return dict(name=name, status='ok', n_fit=len(t), t_fit=t, chi_fit=chi, pos_err_rel=perr, vel_err_rel=verr, chi_ref=chi_ref, n_score=len(score_obs))

if __name__ == '__main__':
    els = json.load(open('elements.json')); refs = json.load(open('refs_all.json'))
    resf = os.environ.get('RESF', 'e2e_state.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        try: r = one(nm, els[nm], refs[nm])
        except Exception as ex: r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1); print(nm, r.get('status'), r.get('n_fit'), np.median(r['t_fit']) if r.get('t_fit') else None, flush=True)
