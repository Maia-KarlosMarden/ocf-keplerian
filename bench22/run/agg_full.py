import json, os, numpy as np
def P(f): return f if os.path.exists(f) else os.path.join('..', 'results', f)
b = {}; c = {}
for f in ('bench_full_all.json',):
    if os.path.exists(P(f)): b.update(json.load(open(P(f))))
for f in ('conv_full_all.json',):
    try: c.update(json.load(open(P(f))))
    except FileNotFoundError: pass
ok = [v for v in b.values() if v.get('status') == 'ok']; print('K6b ok', len(ok), 'of', len(b), [k for k, v in b.items() if v.get('status') != 'ok'])
M = ['chi2', 'chi2_2b', 'V1', 'V2', 'V3']
for tag in ('glob', 'app'):
    print('== reference', tag)
    for m in M:
        r = [v['results'][tag][m] for v in ok]
        ca = [v['results'][tag][m]['kept'] for v in ok if v['close_approach']]; nca = [v['results'][tag][m]['kept'] for v in ok if not v['close_approach']]
        print(f"{m:8s} kept {sum(x['kept'] for x in r):2d}/{len(r)}  CA {sum(ca)}/{len(ca)}  nonCA {sum(nca)}/{len(nca)}  med spearman {np.median([x['spearman_vs_chi2'] for x in r if x['spearman_vs_chi2'] is not None]):.2f}  med rank {np.median([x['rank_ref'] for x in r]):.1f}")
print('cpu med', {m: round(float(np.median([v['cpu_s'][m] for v in ok])), 1) for m in M})
print('V2/chi2 cpu ratio: ratio of medians', round(float(np.median([v['cpu_s']['V2'] for v in ok])/np.median([v['cpu_s']['chi2'] for v in ok])), 3),
      'median of ratios', round(float(np.median([v['cpu_s']['V2']/v['cpu_s']['chi2'] for v in ok])), 3))
print('V3/chi2 median of ratios', round(float(np.median([v['cpu_s']['V3']/v['cpu_s']['chi2'] for v in ok])), 2))
print('n close approach', sum(v['close_approach'] for v in ok))
for m in ('chi2', 'V2', 'chi2_2b'):
    print(m, 'glob failures', [(v['name'], v['results']['glob'][m]['rank_ref']) for v in ok if not v['results']['glob'][m]['kept']])
okc = [v for v in c.values() if v.get('status') == 'ok']; print('K7b ok', len(okc), 'of', len(c), [k for k, v in c.items() if v.get('status') != 'ok'])
for m in M:
    t = [v['T95'][m] for v in okc]; l = [v['ref_lost_at'][m] for v in okc]
    tt = [x for x in t if x is not None]
    print(f"{m:8s} T95 reached {len(tt)}/{len(t)} median {np.median(tt) if tt else None}  <=20d {sum(1 for x in tt if x <= 20)}  lost ref {sum(x is not None for x in l)}")
fm = [v['T95']['chi2'] for v in okc];
for m in ('V2', 'V3'):
    rt = [v['T95']['chi2']/v['T95'][m] for v in okc if v['T95'][m] and v['T95']['chi2']]
    print(m, 'T95 ratio chi2/method: median', np.median(rt) if rt else None, 'n', len(rt), ' faster than chi2 in', sum(1 for x in rt if x > 1), 'slower', sum(1 for x in rt if x < 1))
