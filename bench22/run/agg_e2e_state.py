"""K11b aggregate: how many random-candidate fits reach the reference solution (protocol: prereg_e2e_state.md)."""
import json, sys, math
f = sys.argv[1] if len(sys.argv) > 1 else 'results/e2e_state_all.json'
d = json.load(open(f))
def reach(r, tol):
    return sum(1 for p, v in zip(r['pos_err_rel'], r['vel_err_rel'])
               if p == p and v == v and p <= tol and v <= tol)
rows = [r for r in d.values() if r.get('status') == 'ok']
print('objects:', len(rows), '| fits:', sum(len(r['t_fit']) for r in rows))
for tol in (0.01, 0.10):
    k = [reach(r, tol) for r in rows]
    print(f'tol {tol:.0%}: fits reaching solution {sum(k)} | objects >=7/10: {sum(x>=7 for x in k)} | objects >=1/10: {sum(x>=1 for x in k)}')
    print('  per object:', {r['name']: x for r, x in zip(rows, k)})
n1 = sum(1 for r in rows if reach(r, 0.01) >= 1)
print('P1 (100-150 fits at 1%):', 100 <= sum(reach(r,0.01) for r in rows) <= 150)
print('P2 (11-15 objects >=7/10):', 11 <= sum(reach(r,0.01) >= 7 for r in rows) <= 15)
print('P3 (17-20 objects >=1/10):', 17 <= n1 <= 20)
print('REFUTED (V2 no pre-filter value) if >=16 objects have >=1/10:', n1 >= 16)
