import json, sys, numpy as np
import bench as B, full as F
import bench_link2 as L
from bench_kint import night_attr
name = sys.argv[1]; nshow = int(sys.argv[2])
els = json.load(open('elements.json')); refs = json.load(open('refs_all.json')); el, ref = els[name], refs[name]
obs = B.parse(f'../raw/{name}.rwo')
jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app]); nights = B.clusters(jds, 0.5)
T0 = float(np.mean(jds[:max(6, len(jds)//10)])); E = F.EphX(min(jds.min(), el[0], ref['T0'])-2)
pg = np.array(ref['p']); Tg = ref['T0']; y = F.dense(E, pg, Tg, min(Tg, T0)-1, max(Tg, T0)+1)(T0)[0]; dn = F.dense(E, y, T0, jds.min()-1, jds.max()+1)
nts = []
for idx in nights:
    codes = {}
    for k in idx: codes.setdefault(app[k]['code'], []).append(k)
    for gi in codes.values():
        if len(gi) < 3: continue
        ob = [app[i] for i in sorted(gi, key=lambda i: jds[i])]; nt = night_attr(E, ob); nt['ob'] = ob; nts.append(nt)
nts.sort(key=lambda n: n['ta'])
step = max(1, len(nts)//nshow)
for nt in nts[::step][:nshow]:
    P = L.perfect_att(E, dn, nt); R = nt['att']; span = (nt['ob'][-1]['jd']-nt['ob'][0]['jd'])*24; sg = np.sqrt(np.diag(nt['cov']))
    cd = np.cos(P[1]); da = ((R[0]-P[0]+np.pi) % (2*np.pi)-np.pi)
    z = np.array([da, R[1]-P[1], R[2]-P[2], R[3]-P[3]])/sg
    print(f"ta={nt['ta']:.2f} code={nt['ob'][0]['code']} n={nt['n']} span={span:.1f}h rate~{np.hypot(P[2]*cd,P[3])*206265:.0f}\"/d drate=({(R[2]-P[2])*cd*206265:.1f},{(R[3]-P[3])*206265:.1f}) sig_rate=({sg[2]*cd*206265:.1f},{sg[3]*206265:.1f}) z=({z[0]:.1f},{z[1]:.1f},{z[2]:.1f},{z[3]:.1f}) dpos=({da*cd*206265:.1f},{(R[1]-P[1])*206265:.1f})\"")
