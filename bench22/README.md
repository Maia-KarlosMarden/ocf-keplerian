# Bench test of OCF-LOS on 22 real near-Earth asteroids

Code, protocols and result files behind the papers *OCF as a Pre-Filter for Canonical Orbit Determination: A Bench Test on 22 Near-Earth Asteroids* and *What Worked and What Did Not*.
Author: Karlos Marden Maia, Independent Researcher.

## Main findings (positive and negative)
- OCF-LOS V2 keeps the reference orbit in 16 of 22 objects, the same as a two-body chi^2 control, at 0.15 of the full chi^2 cost (2.9 s against 19.8 s).
- No faster convergence (speed ratio 1.0, 3 claimed), no added discrimination over the two-body control, and the relational anomaly screen is worse than the standard Marsden fit (11 of 16 against 14 of 16, two reversed signs).
- V3 (full-force osculating invariants) keeps 21-22 of 22 including close approaches, at 1.56-1.75x the full chi^2 cost.
- Link2 (Gronchi, Bau, Maro 2015) is implemented in `run/link2.py`; with exact attributables it recovers the reference in 95% of tracklet pairs, with real tracklets 40% (single-site) and 51% after a two-body refinement.
- **K11 (end-to-end cost, exploratory, added after a review of an earlier draft; it weakens the practical case for V2).** Screening 500 candidates and fitting the top 22 costs 0.045 of fitting all 500 with V2, 0.053 with the two-body chi^2 control and 0.057 with the full chi^2 (median fit 3.8 s, 217 fits). The fits dominate, so the choice of screen moves the total by about one percentage point; the full chi^2 keeps the reference in 22 of 22 objects at that cut and V2 in 16. In 16 of 22 objects at least 7 of 10 random candidates also end the fit within 2x of the reference chi^2, so a random-selection baseline is still missing.
- **K11b (same-solution check, pre-registered in `prereg_e2e_state.md`; it refutes the practical case for V2 on its own pre-registered criterion).** A random fit reaches the solution if its position and velocity at T0 are within 1% of the fit started at the reference. 160 of 217 random fits do (163 at 10%). 16 of 22 objects have at least 7 of 10 fits reaching it and 20 of 22 have at least 1 of 10. The refutation condition (at least 16 of 22 objects with at least 1 of 10) is met, so in this setting V2 shows no pre-filter value over random selection. Predictions P1 (100 to 150 fits) and P2 (11 to 15 objects with at least 7 of 10) were wrong, P3 (17 to 20) held. Caveats: 10 random fits per object, not the 22 a screen would keep; the two success definitions differ (rank of the reference against a fit reaching the solution); 22 supplied objects.
- The registered tracklets mixed observatories in 47% of clusters; see the papers for the consequences (K9 9/22 -> K9ss 14/22).

## Quick start for third parties
```bash
cd bench22
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # tested versions: requirements-tested.txt (Python 3.13)
./smoke_test.sh                            # a few minutes; no raw data needed for the first checks
```
1. `smoke_test.sh` runs the Link2 synthetic validation (`run/test_link2.py`), then recomputes every headline number of the papers from the shipped `results/*.json` (`run/summarize_results.py`, 31 checks), and the two aggregate scripts. If the raw data are present it also runs K10 on one object.
2. To rerun the experiments: `python run/fetch_data.py` (downloads the 22 ESA NEOCC `.rwo` files into `raw/` and compares them with `raw/SHA256SUMS`), then `./run_all.sh`. It works in a scratch copy `rerun/`, so `results/` is never overwritten. Expect hours of CPU on two cores (Duende alone took 28 min in K6b). `NAMES="2101 1566" ./run_all.sh` restricts the run to some objects.
3. **Data snapshot.** The papers used ESA files downloaded in November 2026. ESA updates them as observations arrive; `fetch_data.py` tells you which files differ from the snapshot, and the numbers then change slightly. The scripts are deterministic given the files (seeded ensembles), up to floating-point differences between library versions. `fetch_data.py` was written from ESA's published URL pattern and has **not** been run against the live server by its author.
4. Conventions: scripts are flat and must be run from `run/` (they read `elements.json`, `refs_all.json` and `../raw/<designation>.rwo`); `RESF=<file>` sets the output file; `NPAIR` and `NCAND` shrink K10 and K9 for quick tests.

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
| K11 | `e2e_cost.py`, `agg_e2e.py` | `e2e_cost_all.json`, `agg_e2e_output.txt` |
| K11b | `e2e_state.py`, `agg_e2e_state.py` | `e2e_state_all.json`, `agg_e2e_state_output.txt` |

Aggregates: `python agg_full.py`, `python agg_link2.py` (they read the merged JSON in the current directory, so copy the file from `results/`).

## Requirements
Python 3.11+, numpy, scipy, astropy, jplephem, de421, mpc_obscodes, mpmath (Link2). Scripts were run on two cores; K9 takes about 2 h CPU, K9ss about 45 min.

## Known limits
Radar enters references only; scoring set thinned to 300 observations; 12 JPL perturbers and same-night weighting not modelled; the 22 objects were supplied, not drawn blind; Link2 lacks the Delta a,l chi^2 gate; no false-pair or multi-arc linkage test; no comparison with Link3, digest2 or HelioLinC. CPU ratios come from unvectorised Python. K11 used 10 random candidates per object, the thinned scoring set and a 90 s limit per fit, and was designed after seeing the K6b results.

## What was tested before release
In a clean virtual environment (Python 3.13, `requirements.txt`): `smoke_test.sh` passes (31 of 31 headline checks, Link2 synthetic recovery, both aggregate scripts, K10 on object 1566 with ESA files present). With object 2101 alone, `refs.py`, `bench_kint.py`, `bench_kint_ss.py`, `bench_link2.py` and `bench_link2dc.py` ran end to end through `run_all.sh`'s scratch-copy mechanism; `bench_full.py` started correctly but was stopped for time, and `conv_full.py` was not run in that test. The full reproduction of every number from raw data (hours) has not been repeated in the release package.
