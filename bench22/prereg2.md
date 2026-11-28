# K9ss and K10d - PRE-REGISTRATION (written before either was run)
Motivation: 47% of the registered night clusters mix observatories (see Sect. 6.5). Both tests use tracklets = one observatory code, same night cluster (gap <= 0.5 d), span <= 0.25 d, >= 3 observations.
K9ss: bench_kint.py unchanged except for the tracklet definition above; kappa = 1e-3 only; same 500-candidate ensembles and seeds; same retention rule (reference in top 22/500).
  Reported next to K9; the registered K9 verdict is not replaced. Prediction: retention rises from 9/22 to about 12/22, still below V2 (16/22).
K10d: the single-site pairs of K10 (same seed, windows A and B only), every valid Link2 root is refined by a two-body least-squares fit (6 parameters at t2 - rho2/c, light-time included,
  normalised residuals, Levenberg-Marquardt, <= 25 evaluations, <= 24 observations used per pair, thinned evenly). Recovery (loose) as in K10, on the refined state; selection = lowest refined rms.
  Prediction: pooled recovery of A+B pairs rises from 40% to about 55%; objects retained (>=50% of pairs) rises from 6/21 to about 11/21. Pass if >= 16/21 (V2 level).
Mon Nov 23 21:27:40 UTC 2026
