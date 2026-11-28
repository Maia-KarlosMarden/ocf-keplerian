import json, sys, numpy as np
import bench as B, full as F
import bench_link2 as L
from bench_kint import night_attr
name = sys.argv[1]
els = json.load(open('elements.json')); refs = json.load(open('refs_all.json')); el, ref = els[name], refs[name]
obs = B.parse(f'../raw/{name}.rwo')
jd_approx = np.array([367*o['yy'] - (7*(o['yy']+(o['mm']+9)//12))//4 + (275*o['mm'])//9 + o['dd'] + 1721013.5 for o in obs])
g = max(B.clusters(jd_approx, 60.0), key=len); app = [obs[i] for i in sorted(g, key=lambda i: jd_approx[i])]
app = B.add_times_sites(app); jds = np.array([o['jd'] for o in app]); nights = B.clusters(jds, 0.5)
T0 = float(np.mean(jds[:max(6, len(jds)//10)])); E = F.EphX(min(jds.min(), el[0], ref['T0'])-2)
pg = np.array(ref['p']); Tg = ref['T0']; y = F.dense(E, pg, Tg, min(Tg, T0)-1, max(Tg, T0)+1)(T0)[0]; dn = F.dense(E, y, T0, jds.min()-1, jds.max()+1)
nts = []
for idx in nights:
    if len(idx) < 3: continue
    ob = [app[i] for i in sorted(idx, key=lambda i: jds[i])]; nt = night_attr(E, ob); nt['ob'] = ob; nts.append(nt)
for k, nt in enumerate(nts[:int(sys.argv[2]) if len(sys.argv) > 2 else 8]):
    P = L.perfect_att(E, dn, nt); R = nt['att']; span = (nt['ob'][-1]['jd']-nt['ob'][0]['jd'])*24
    da = ((R[0]-P[0]+np.pi) % (2*np.pi)-np.pi)*np.cos(P[1])*206265; dd = (R[1]-P[1])*206265
    Q = L.quad_att(nt['ob'], nt['ta']) if nt['n'] >= 5 else R
    print(f"   quad drate=({(Q[2]-P[2])*np.cos(P[1])*206265:.2f},{(Q[3]-P[3])*206265:.2f}) dpos=({((Q[0]-P[0]+np.pi)%(2*np.pi)-np.pi)*np.cos(P[1])*206265:.2f},{(Q[1]-P[1])*206265:.2f})")
    print(f"night {k} ta={nt['ta']:.3f} n={nt['n']} span={span:.1f}h  dpos(arcsec)=({da:.2f},{dd:.2f})  rate real=({R[2]*np.cos(P[1])*206265:.1f},{R[3]*206265:.1f}) perfect=({P[2]*np.cos(P[1])*206265:.1f},{P[3]*206265:.1f}) arcsec/d  drate=({(R[2]-P[2])*np.cos(P[1])*206265:.2f},{(R[3]-P[3])*206265:.2f})")
