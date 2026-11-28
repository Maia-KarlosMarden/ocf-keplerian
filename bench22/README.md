# Bench test of OCF-LOS on 22 real near-Earth asteroids

Code, protocols and result files behind the papers *OCF as a Pre-Filter for Canonical Orbit Determination: A Bench Test on 22 Near-Earth Asteroids* and *What Worked and What Did Not*.
Author: Karlos Marden Maia, Independent Researcher.

## Main findings (positive and negative)
- OCF-LOS V2 keeps the reference orbit in 16 of 22 objects, the same as a two-body chi^2 control, at 0.15 of the full chi^2 cost (2.9 s against 19.8 s).
- No faster convergence (speed ratio 1.0, 3 claimed), no added discrimination over the two-body control, and the relational anomaly screen is worse than the standard Marsden fit (11 of 16 against 14 of 16, two reversed signs).
- V3 (full-force osculating invariants) keeps 21-22 of 22 including close approaches, at 1.56-1.75x the full chi^2 cost.
- Link2 (Gronchi, Bau, Maro 2015) is implemented in `run/link2.py`; with exact attributables it recovers the reference in 95% of tracklet pairs, with real tracklets 40% (single-site) and 51% after a two-body refinement.
- The registered tracklets mixed observatories in 47% of clusters; see the papers for the consequences (K9 9/22 -> K9ss 14/22).

## Layout
- `run/` scripts (flat imports; run from inside this directory). `run/elements.json`, `run/truth.json`, `run/refs_all.json` are inputs.
- `results/` every result JSON and the printed aggregates (`agg_full_output.txt`, `agg_link2_output.txt`).
- `raw/` is empty: put the 22 ESA NEOCC `.rwo` observation files here, named `<designation>.rwo` (public data from the NEOCC; not redistributed here). Scripts read `../raw/<name>.rwo`.
- `prereg_link2.md`, `prereg2.md` protocols and predictions written before the runs of K10, K9ss and K10d. The earlier protocols (K6-K9) are in the paper.

## Tests and scripts
| Test | Script | Result file |
|---|---|---|
| K6 / K7 / K8 | `bench.py`, `conv.py`, `anomaly.py`, `full.py` | `bench_results_22NEAs.json`, `conv_all.json`, `full_all.json`, `anom_all.json` |
| reference orbits | `refs.py` | `refs_all.json` |
| K6b | `bench_full.py` | `bench_full_all.json` |
| K7b | `conv_full.py` | `conv_full_all.json` |
| K9 and controls | `bench_kint.py`, `bench_kint2.py`, `bench_kint3.py` | `bench_kint_all.json`, `bench_kint_app_all.json`, `bench_kint_win30_all.json` |
| K9ss | `bench_kint_ss.py` | `bench_kint_ss_all.json` |
| Link2 | `link2.py` (run it for the synthetic validation) | |
| K10 | `bench_link2.py`, `agg_link2.py` | `bench_link2_all.json` |
| K10d | `bench_link2dc.py` | `bench_link2dc_all.json` |

Aggregates: `python agg_full.py`, `python agg_link2.py` (they read the merged JSON in the current directory, so copy the file from `results/`).

## Requirements
Python 3.11+, numpy, scipy, astropy, jplephem, de421, mpc_obscodes, mpmath (Link2). Scripts were run on two cores; K9 takes about 2 h CPU, K9ss about 45 min.

## Known limits
Radar enters references only; scoring set thinned to 300 observations; 12 JPL perturbers and same-night weighting not modelled; the 22 objects were supplied, not drawn blind; Link2 lacks the Delta a,l chi^2 gate; no false-pair or multi-arc linkage test; no comparison with Link3, digest2 or HelioLinC. CPU ratios come from unvectorised Python.
