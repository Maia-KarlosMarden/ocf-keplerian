"""Recompute the headline numbers of the papers from the shipped result files (no raw data, no ephemeris needed) and compare with the published values.
Usage: python summarize_results.py   (from bench22/run). Exit code 1 if any check fails."""
import json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
L = lambda f: json.load(open(os.path.join(R, f)))
checks = []
def chk(name, got, want, tol=0.0005):
    ok = abs(got-want) <= tol; checks.append(ok); print(f"{'OK  ' if ok else 'FAIL'} {name}: got {got:.3f}, expected {want}")

b = L('bench_full_all.json'); okb = [v for v in b.values() if v.get('status') == 'ok']
for m, w in (('chi2', 22), ('chi2_2b', 16), ('V1', 16), ('V2', 16), ('V3', 21)):
    chk(f'K6b kept (global reference) {m}', sum(v['results']['glob'][m]['kept'] for v in okb), w)
chk('K6b V2/chi2 CPU ratio of medians', float(np.median([v['cpu_s']['V2'] for v in okb])/np.median([v['cpu_s']['chi2'] for v in okb])), 0.15, 0.006)

k9 = L('bench_kint_all.json'); chk('K9 kept (kappa=1e-3)', sum(v['results']['0.001']['kept'] for v in k9.values() if v.get('status') == 'ok'), 9)
ks = L('bench_kint_ss_all.json'); chk('K9ss kept', sum(v['results']['0.001']['kept'] for v in ks.values() if v.get('status') == 'ok'), 14)

d = L('bench_link2_all.json')
def link(mode):
    P = [p for v in d.values() for p in v['pairs'] if p['mode'] == mode and 'error' not in p and p['window'] in 'AB']
    kept = tot = 0
    for v in d.values():
        q = [p for p in v['pairs'] if p['mode'] == mode and 'error' not in p and p['window'] in 'AB']
        if q: tot += 1; kept += np.mean([p['rec_loose'] for p in q]) >= 0.5
    return float(np.mean([p['rec_loose'] for p in P])), kept
for mode, (pool, kept) in {'real': (0.111, 0), 'lin_ss': (0.396, 6), 'quad_ss': (0.408, 8), 'perfect': (0.949, 22)}.items():
    g = link(mode); chk(f'K10 {mode} pooled recovery A+B', g[0], pool); chk(f'K10 {mode} objects retained', g[1], kept)

dc = L('bench_link2dc_all.json'); bef = aft = n = kb = ka = 0
for v in dc.values():
    p = [x for x in v.get('pairs', []) if 'error' not in x]
    if not p: continue
    n += len(p); bef += sum(x['rec_before'] for x in p); aft += sum(x['rec_after'] for x in p)
    kb += np.mean([x['rec_before'] for x in p]) >= .5; ka += np.mean([x['rec_after'] for x in p]) >= .5
chk('K10d pooled recovery before', bef/n, 0.396); chk('K10d pooled recovery after', aft/n, 0.509)
chk('K10d objects retained before', kb, 6); chk('K10d objects retained after', ka, 12)

import agg_e2e as A2
chk('K11 median fraction of fitting all 500, V2 screen', float(np.median([r['V2'] for r in A2.rows])), 0.045, 0.002)
chk('K11 same, two-body chi2 screen', float(np.median([r['two_body'] for r in A2.rows])), 0.053, 0.002)
chk('K11 same, full chi2 screen', float(np.median([r['full'] for r in A2.rows])), 0.057, 0.002)
chk('K11 median downstream fit time (s)', float(np.median([r['t_fit'] for r in A2.rows])), 3.76, 0.05)
chk('K11 fits ending within 2x of the reference chi2', sum(r['near'] for r in A2.rows), 156)
chk('K11 objects with >=7 of 10 near-reference fits', sum(r['near'] >= 7 for r in A2.rows), 16)
chk('K11 objects with >=1 near-reference fit', sum(r['near'] >= 1 for r in A2.rows), 20)

# K11b: same-solution check (protocol: prereg_e2e_state.md)
_st = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'results', 'e2e_state_all.json')))
def _reach(r, tol=0.01):
    return sum(1 for p, v in zip(r['pos_err_rel'], r['vel_err_rel']) if p == p and v == v and p <= tol and v <= tol)
_k = [_reach(r) for r in _st.values() if r.get('status') == 'ok']
chk('K11b fits reaching the reference solution (1%)', sum(_k), 160)
chk('K11b objects with >=7 of 10 fits reaching it', sum(x >= 7 for x in _k), 16)
chk('K11b objects with >=1 of 10 fits reaching it', sum(x >= 1 for x in _k), 20)
chk('K11b refutation condition met (>=16 objects with >=1 of 10)', float(sum(x >= 1 for x in _k) >= 16), 1.0)
print(f"\n{sum(checks)}/{len(checks)} checks passed"); sys.exit(0 if all(checks) else 1)
