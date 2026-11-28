"""
K7b: K7 repeated with the full noise model (protocol in the paper, section 6, written before the run).
Planets + Ceres/Pallas/Vesta/Hygiea + Earth J2 in the full chi2 and V3 trajectories; reference candidate #0 = global fit
(all optical any year + radar). Ensemble, seeds, arcs, survival rule as conv.py.
"""
import json, os, sys, time
import numpy as np
from scipy.stats import chi2 as CHI2
import bench as B
import full as F
import conv as C

class EphY(F.EphX):
    """EphX with a combined spline .s (14 bodies) so that conv.py's vectorised calls work."""
    def __init__(self, jd0):
        super().__init__(jd0)
        outer = self
        class S:
            def __call__(s, t, der=0):
                return np.concatenate([outer.b.s(t, der), outer.a(t, der)], axis=-2)
        self.s = S()

C.rhs_factory = lambda E: F.rhs_full(E, 0.0)

def run(name, el, ref, N=500, cap=300, seed=7, log=print):
    t_start = time.time()
    obs = B.parse(f'../raw/{name}.rwo')
    jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
    g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
    app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app]); t0 = jds.min()
    first = [o for o in app if o['jd'] <= t0+0.5]
    if len(first) < 3: first = sorted(app, key=lambda o: o['jd'])[:3]
    E = EphY(min(jds.min(), el[0], ref['T0'])-2)
    ta, u, du, O, Od = C.attributable(E, first)
    pg = np.array(ref['p']); Tg = ref['T0']
    y_ref = F.dense(E, pg, Tg, min(Tg, ta)-1, max(Tg, ta)+1)(ta)[0]
    rng = np.random.default_rng(seed)
    ens, tries = C.ar_ensemble(E, ta, u, du, O, Od, N, rng)
    cands = np.vstack([y_ref[None, :], ens])
    win = [o for o in app if o['jd'] <= t0+max(C.ARCS)]
    step = max(1, int(np.ceil(len(win)/cap))); sc = win[::step]
    for o in first:
        if o not in sc: sc.append(o)
    sc.sort(key=lambda o: o['jd']); jsc = np.array([o['jd'] for o in sc])
    D = dict(jd=jsc, O=np.array([E.p(o['jd'])[3]+o['site'] for o in sc]), u=np.array([B.los_vec(o) for o in sc]),
             upa=np.array([B.los_vec(o, o['ra_rms'], 0) for o in sc]), upd=np.array([B.los_vec(o, 0, o['de_rms']) for o in sc]),
             ra=np.radians([o['ra'] for o in sc]), dec=np.radians([o['dec'] for o in sc]),
             rab=np.array([o['ra_bias'] for o in sc]), deb=np.array([o['de_bias'] for o in sc]),
             w1=np.array([1/o['ra_rms']**2 for o in sc]), w2=np.array([1/o['de_rms']**2 for o in sc]))
    Cm = {m: np.zeros((len(cands), len(sc))) for m in C.METHODS}; cpu = 0.0
    for i, y in enumerate(cands):
        a = time.time(); c = C.contribs(E, y, ta, D); cpu += time.time()-a
        for m in C.METHODS: Cm[m][i] = c[m]
    res = dict(name=name, status='ok', rms_ref_opt=ref['rms_opt'], n_first=len(first), n_ens=len(ens), ar_tries=tries,
               t0=float(t0), arcs={}, cpu_s=cpu)
    for T in C.ARCS:
        msk = jsc <= t0+T; n = int(msk.sum())
        if n < 3: continue
        rec = dict(n_obs=n)
        for m in C.METHODS:
            s = Cm[m][:, msk].sum(1); dof = n if m == 'V1' else 2*n
            thr = CHI2.ppf(0.9973, dof); alive = s <= thr
            rec[m] = dict(survivors=int(alive.sum()), ref_alive=bool(alive[0]), frac=float(alive.sum()/len(cands)))
        res['arcs'][str(T)] = rec
    res['T95'] = {}; res['ref_lost_at'] = {}
    for m in C.METHODS:
        t95 = None; lost = None
        for T in C.ARCS:
            r_ = res['arcs'].get(str(T))
            if r_ is None: continue
            if not r_[m]['ref_alive'] and lost is None: lost = T
            if t95 is None and r_[m]['ref_alive'] and r_[m]['survivors'] <= 0.05*len(cands): t95 = T
        res['T95'][m] = t95; res['ref_lost_at'][m] = lost
    res['wall_s'] = time.time()-t_start
    log(f"{name}: first={len(first)} T95={res['T95']} lost={res['ref_lost_at']} ({res['wall_s']:.0f}s)")
    return res

if __name__ == '__main__':
    els = json.load(open('elements.json')); refs = {}
    for f in ('refs_all.json', 'refsA.json', 'refsB.json', 'refs.json'):
        if os.path.exists(f): refs.update(json.load(open(f)))
    resf = os.environ.get('RESF', 'conv_full.json'); done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        if nm not in refs or 'p' not in refs[nm]: print(nm, 'sem referencia', flush=True); continue
        try: r = run(nm, els[nm], refs[nm], log=lambda s: print(s, flush=True))
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {type(ex).__name__}: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1, default=float)
