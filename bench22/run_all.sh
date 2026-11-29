#!/usr/bin/env bash
# Full reproduction in dependency order, in a scratch copy (bench22/rerun/) so the shipped results/ are never overwritten.
# Needs ../raw/*.rwo (python run/fetch_data.py). Hours of CPU; every step resumes (finished objects are skipped).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; W="$HERE/rerun"
mkdir -p "$W/run"; cp "$HERE"/run/*.py "$HERE/run/elements.json" "$HERE/run/truth.json" "$HERE"/run/asteroids*.json "$W/run/"; ln -sfn "$HERE/raw" "$W/raw"
cd "$W/run"
NAMES=${NAMES:-$(python -c "import json;print(' '.join(json.load(open('elements.json'))))")}
each() { local out=$1; shift; echo "== $out"; for n in $NAMES; do RESF=$out "$@" "$n" || true; done; }
each refs_all.json        python refs.py                    # reference orbits (the other steps read refs_all.json)
for n in $NAMES; do                                          # K6b; Duende needs the 8 s per-propagation limit declared in the paper
  if [ "$n" = 367943 ]; then L=8; else L=0; fi; RESF=bench_full_all.json LIMIT=$L python bench_full.py "$n" || true; done
each conv_full_all.json   python conv_full.py               # K7b
each bench_kint_all.json  python bench_kint.py              # K9 (three model floors)
each bench_kint_ss_all.json python bench_kint_ss.py         # K9ss
each bench_link2_all.json python bench_link2.py             # K10
each bench_link2dc_all.json python bench_link2dc.py         # K10d
each e2e_cost_all.json    python e2e_cost.py                # K11 (needs bench_full_all.json from K6b for the aggregate)
echo "Done. New results are in $W/run/*.json; compare with $HERE/results/. To check them with the summary script:"
echo "  mkdir -p $W/results && cp $W/run/*_all.json $W/results/ && (cd $W/run && python summarize_results.py)"
