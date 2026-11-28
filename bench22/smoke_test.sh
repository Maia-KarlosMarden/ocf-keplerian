#!/usr/bin/env bash
# Quick checks (a few minutes, no raw data needed for the first three): installation, Link2 synthetic validation, headline numbers from shipped results.
# With raw data in ../raw, it also runs K10 on one object with few pairs.
set -e
cd "$(dirname "$0")/run"
python test_link2.py
python summarize_results.py
python agg_link2.py > /dev/null && echo "agg_link2.py OK"
python agg_full.py > /dev/null && echo "agg_full.py OK"
if [ -f ../raw/1566.rwo ]; then RESF=/tmp/smoke_link2.json NPAIR=2 python bench_link2.py 1566 | grep -v -i warn; else echo "(raw data not present: skipping the real-data step; run: python fetch_data.py)"; fi
