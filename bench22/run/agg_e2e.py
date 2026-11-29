"""K11 aggregate: end-to-end cost of screen + fit of the top 22 against fitting all 500 candidates.
Reads ../results/e2e_cost_all.json (timing of the downstream fit, e2e_cost.py) and ../results/bench_full_all.json (screen CPU, K6b).
Usage: python agg_e2e.py   (from bench22/run)"""
import json, os, statistics as st
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
e = json.load(open(os.path.join(R, 'e2e_cost_all.json'))); b = json.load(open(os.path.join(R, 'bench_full_all.json')))
rows = []
for k, v in sorted(e.items()):
    if v.get('status') != 'ok': continue
    t = np.array(v['t_fit']); tf = float(np.median(t)); c = b[k]['cpu_s']; A = 500*tf
    chi = np.array(v['chi_fit']); ok = np.isfinite(chi); near = int(((chi <= 2*v['chi_ref']) & ok).sum())
    rows.append(dict(name=k, t_fit=tf, fit_all=A, V2=(c['V2']+22*tf)/A, two_body=(c['chi2_2b']+22*tf)/A, full=(c['chi2']+22*tf)/A, n=len(t), conv=int(ok.sum()), near=near))
if __name__ == '__main__':
    print('object   t_fit(s)  fit-all(s)   V2    2body  full   fits conv near-ref')
    for r in rows: print(f"{r['name']:9s}{r['t_fit']:7.1f}{r['fit_all']:11.0f}{r['V2']:8.3f}{r['two_body']:7.3f}{r['full']:7.3f}{r['n']:6d}{r['conv']:5d}{r['near']:7d}")
    for m in ('V2', 'two_body', 'full'): print(m, 'median fraction of fitting all 500:', round(st.median(r[m] for r in rows), 3))
    print('median fit time (s):', round(st.median(r['t_fit'] for r in rows), 2), '| fits:', sum(r['n'] for r in rows), '| not converged or timed out:', sum(r['n']-r['conv'] for r in rows))
    print('fits ending within 2x of the reference chi2:', sum(r['near'] for r in rows), 'of', sum(r['n'] for r in rows))
    print('objects with >=7 of 10 near-reference fits:', sum(r['near'] >= 7 for r in rows), '| with >=1:', sum(r['near'] >= 1 for r in rows))
