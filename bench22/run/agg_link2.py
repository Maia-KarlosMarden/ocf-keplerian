import json, os, numpy as np, sys
f = 'bench_link2_all.json'; f = f if os.path.exists(f) else os.path.join('..', 'results', f)
d = json.load(open(f))
MODES = ['real', 'lin_ss', 'quad_ss', 'perfect']
def ok(p): return 'error' not in p
print(f"objects: {len(d)}; errors in pairs: {sum(not ok(p) for v in d.values() for p in v['pairs'])}")
for mode in MODES:
    P = [(n, p) for n, v in d.items() for p in v['pairs'] if p['mode'] == mode and ok(p)]
    print(f"\n=== mode {mode}: {len(P)} pairs")
    for w in 'ABC':
        q = [p for n, p in P if p['window'] == w]
        if not q: continue
        print(f"  window {w}: n={len(q)} loose={np.mean([p['rec_loose'] for p in q]):.2f} tight={np.mean([p['rec_tight'] for p in q]):.2f} "
              f"er<=0.3 any={np.mean([p.get('er_min', 9) <= 0.3 for p in q]):.2f} valid_roots median={np.median([p['n_valid'] for p in q]):.0f} "
              f"none_valid={np.mean([p['n_valid'] == 0 for p in q]):.2f}")
    # object-level retention A+B
    kept, tot, rows = 0, 0, []
    for n, v in d.items():
        q = [p for p in v['pairs'] if p['mode'] == mode and ok(p) and p['window'] in 'AB']
        if not q: rows.append((n, None)); continue
        f = np.mean([p['rec_loose'] for p in q]); tot += 1; kept += f >= 0.5; rows.append((n, f, len(q)))
    print(f"  K10a object retention (>=50% of A+B pairs loose-recovered): {kept}/{tot}")
    print("   per object:", ' '.join(f"{r[0]}:{'NA' if r[1] is None else f'{r[1]:.2f}'}" for r in rows))
    ab = [p for n, p in P if p['window'] in 'AB']
    rec = [p for p in ab if p['rec_loose']]
    print(f"  K10b selection among recovered A+B pairs: {np.mean([p['best_loose'] for p in rec]) if rec else float('nan'):.2f} (n={len(rec)}); pooled recovery A+B={np.mean([p['rec_loose'] for p in ab]):.3f}")
    print(f"  link2 time per pair: mean={np.mean([p['t_link2'] for n, p in P])*1000:.0f} ms; matched roots median={np.median([p['matched'] for n, p in P]):.0f}; real roots median={np.median([p['n_real'] for n, p in P]):.0f}")
    # exploratory: object retention at looser 0.3 threshold
    k3 = 0; t3 = 0
    for n, v in d.items():
        q = [p for p in v['pairs'] if p['mode'] == mode and ok(p) and p['window'] in 'AB']
        if q: t3 += 1; k3 += np.mean([p.get('er_min', 9) <= 0.3 for p in q]) >= 0.5
    print(f"  (exploratory) object retention with er<=0.3 (position only): {k3}/{t3}")
