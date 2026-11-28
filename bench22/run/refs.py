"""Global reference orbit per object (K6b/K7b): all accepted optical obs (any year) + radar, full force model, staged fit.
Same procedure as full.py (K8b), gravity-only. Saves state p (6) at epoch T0."""
import json, os, sys, time
import numpy as np
import bench as B
import full as F

def ref(name, el):
    t = time.time()
    obs, rad = F.load(name)
    jd = np.array([o['jd'] for o in obs]); T0 = float(np.median(jd))
    E = F.EphX(min(jd.min(), min([r['jd'] for r in rad], default=jd.min()))-2)
    D = dict(jd=jd, O=np.array([E.p(o['jd'])[3]+o['site'] for o in obs]),
             ra=np.radians([o['ra'] for o in obs]), dec=np.radians([o['dec'] for o in obs]),
             rab=np.array([o['ra_bias'] for o in obs]), deb=np.array([o['de_bias'] for o in obs]), rad=rad)
    D['w'] = np.concatenate([B.weights(obs), [1/r['sig']**2 for r in rad]])
    allt = np.concatenate([jd, [r['jd'] for r in rad]]); D['tmin'], D['tmax'] = allt.min()-0.05, allt.max()+0.01
    r_, v_ = B.kep2cart(B.GM_S, el[2], el[1], *np.radians(el[3:7]))
    y_jpl = np.concatenate([r_+E.p(el[0])[0], v_+E.v(el[0])[0]])
    p = F.dense(E, y_jpl, el[0], min(el[0], T0)-1, max(el[0], T0)+1)(T0)[0]
    Dopt = dict(D, rad=[], w=D['w'][:2*len(obs)])
    for stage in (Dopt, D):
        chi_prev = None
        for cyc in range(8):
            J = F.jac(E, p, T0, stage, range(6), False)
            p, chi, r, _ = F.gn(E, p, T0, stage, J, False)
            if chi_prev is not None and abs(chi_prev-chi) < 1e-3*max(1.0, chi): break
            chi_prev = chi
    nopt = 2*len(obs)
    return dict(name=name, T0=T0, p=p.tolist(), n_opt=len(obs), n_rad=len(rad), chi2=chi, dof=len(D['w'])-6,
                rms_opt=float(np.sqrt(np.mean(r[:nopt]**2))), wall_s=time.time()-t)

if __name__ == '__main__':
    els = json.load(open('elements.json')); resf = os.environ.get('RESF', 'refs.json')
    done = json.load(open(resf)) if os.path.exists(resf) else {}
    for nm in sys.argv[1:]:
        if nm in done: continue
        try: r = ref(nm, els[nm]); print(nm, f"opt={r['n_opt']} rad={r['n_rad']} rms={r['rms_opt']:.2f} chi2/dof={r['chi2']/r['dof']:.2f} ({r['wall_s']:.0f}s)", flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(name=nm, status=f'erro: {ex}')
        done[nm] = r; json.dump(done, open(resf, 'w'), indent=1)
