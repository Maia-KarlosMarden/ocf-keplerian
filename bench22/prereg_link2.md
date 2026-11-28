# K10 - Link2 (Gronchi, Bau, Maro 2015) on the 22-NEA bench - PRE-REGISTRATION
Written before any real-data Link2 run (only the noise-free synthetic validation in link2.py had been run).

Implementation: link2.py (exact elimination of Sect. 5, 60-digit arithmetic; 9 matched roots in the 3 synthetic cases, residual ~1e-60).
Not implemented: the Delta_{a,l} chi^2 compatibility gate (needs covariance propagation through the roots); ranking uses the paper's rms-vs-Keplerian-motion rule.

Data: same apparition group and nights (0.5 d clustering) as K9; tracklets = nights with >= 3 optical observations; linear attributable fit (night_attr).
Pairs: gap windows A (0.4,5] d, B (5,20] d, C (20,60] d; up to 8 random pairs per window per object (seed 1).
Truth: global full-force reference (refs_all.json) at t2 - rho2/c.
Valid root: real, rho1>0, rho2>0, both Keplerian orbits bound (E<0, mu=GM_sun).
Recovery (loose): a valid root with |dr|/rho2_ref <= 0.10 and |dv|/|v_ref| <= 0.10. Tight: both <= 0.02.
Selection: valid root with the smallest normalised rms of two-body propagation over the observations of both nights (light-time included).
Modes: 'real' (observed attributables) and 'perfect' (attributables computed exactly from the reference; isolates model/Keplerian error from noise).

K10a (retention): object retained if >= 50% of its pairs in windows A+B have loose recovery.  PASS = >= 16/22 (the V2 level in K6b).
K10b (selection): among recovered pairs, rms-best root is the recovered one in >= 80%.
K10c (noise-free control): K10a computed with 'perfect' attributables >= 20/22 (otherwise the Keplerian model floor limits Link2 on this data).
Predictions (mine, before running): K10a about 9/22 (plausible 5-13) -> FAIL; K10b about 70%; K10c about 18/22; median valid roots per pair about 4;
cost about 0.1-0.3 s per pair in mpmath (not comparable to the vectorised-less V2 timings).
Caveat fixed in advance: V2/K9 rank 500 candidates of one object; Link2 generates <= 9 candidates per pair. The 'retained' counts are compared by analogy only.
No false-pair (cross-object) test: the 22 objects do not share apparitions and sky regions, so false pairs would be rejected trivially.
Mon Nov 23 21:11:00 UTC 2026
