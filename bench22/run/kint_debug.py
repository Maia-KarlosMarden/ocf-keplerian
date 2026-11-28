import json, sys, numpy as np
import bench_kint as K, bench as B, full as F
name=sys.argv[1]; els=json.load(open('elements.json')); refs=json.load(open('refs_all.json')); el=els[name]; ref=refs[name]
obs=B.parse(f'../raw/{name}.rwo')
jd_approx=np.array([367*o['yy']-(7*(o['yy']+(o['mm']+9)//12))//4+(275*o['mm'])//9+o['dd']+1721013.5 for o in obs])
g=max(B.clusters(jd_approx,60.0),key=len); app=[obs[i] for i in sorted(g,key=lambda i:jd_approx[i])]; app=B.add_times_sites(app); jds=np.array([o['jd'] for o in app])
nights=B.clusters(jds,0.5); short=[]; k=0
while k<len(nights) and (k<3 or len(short)<6): short+=[app[i] for i in nights[k]]; k+=1
T0=float(np.mean([o['jd'] for o in short])); E=F.EphX(min(jds.min(),el[0],ref['T0'])-2)
pg=np.array(ref['p']); Tg=ref['T0']; y=F.dense(E,pg,Tg,min(Tg,T0)-1,max(Tg,T0)+1)(T0)[0]
Sg0,Sd0=E.p(T0)[0],E.v(T0)[0]; r0,v0=y[:3]-Sg0,y[3:]-Sd0; c0,L0=K.cL(r0,v0); c0n=np.linalg.norm(c0)
print('span days',jds.max()-jds.min(),'T0',T0)
for idx in nights:
    if len(idx)<2: continue
    nt=K.night_attr(E,[app[i] for i in sorted(idx,key=lambda i:jds[i])])
    rn,vn=K.kepler(r0,v0,nt['ta']-T0); u,_=K.uvec(*nt['att']); d=rn+nt['S']-nt['O']; x0=(float(np.linalg.norm(d)),float(u@(vn+nt['Sd']-nt['Od'])))
    M=K.whiten(nt,*x0,c0n,1e-3); s=K.night_score(nt,M,c0,L0,x0)
    # unwhitened integral drift: candidate integrals vs those of the propagated state
    c1,L1=K.cL(rn,vn)
    print(f"t={nt['ta']-T0:7.1f}d n={nt['n']:3d} score={s:10.3g}  rho0={x0[0]:.4f} dL={np.linalg.norm(L1-L0):.2e}")
print('--- detail')
from scipy.optimize import least_squares
for idx in nights:
    if len(idx)<2: continue
    nt=K.night_attr(E,[app[i] for i in sorted(idx,key=lambda i:jds[i])])
    if abs(nt['ta']-T0-84.8)>0.3 and abs(nt['ta']-T0-82.2)>0.3: continue
    rn,vn=K.kepler(r0,v0,nt['ta']-T0); u,_=K.uvec(*nt['att']); d=rn+nt['S']-nt['O']; x0=(float(np.linalg.norm(d)),float(u@(vn+nt['Sd']-nt['Od'])))
    M=K.whiten(nt,*x0,c0n,1e-3)
    f0=np.concatenate([c0,L0])
    def res(x):
        c,L=K.cL(*K.state(nt,nt['att'],x[0],x[1])); return M@(f0-np.concatenate([c,L]))
    print('night t',nt['ta']-T0,'n',nt['n'],'x0',x0,'res(x0)^2',float(res(x0)@res(x0)))
    sol=least_squares(res,x0,method='lm',x_scale=[max(abs(x0[0]),1e-3),max(abs(x0[1]),1e-4)],xtol=1e-10,ftol=1e-10,max_nfev=60)
    print(' sol x',sol.x,'cost*2',float(sol.fun@sol.fun),'nfev',sol.nfev,sol.message)
    c,L=K.cL(*K.state(nt,nt['att'],*sol.x)); print(' f(c)',f0[:3]-c,' f(L)',f0[3:]-L)
    print(' sigma attr', np.sqrt(np.diag(nt['cov'])), 'att',nt['att'])
    # predicted vs observed rates
    ap=nt['att']; up,dup=K.uvec(*ap); vb=vn+nt['Sd']
    u_pred=(rn+nt['S']-nt['O']); u_pred/=np.linalg.norm(u_pred)
    print(' angle diff u_pred-u_obs (arcsec)',np.degrees(np.arccos(np.clip(u_pred@up,-1,1)))*3600)
