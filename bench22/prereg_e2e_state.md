# Protocol for K11b (written before the run, 2026-11-29)

Question. In K11, a fit "near the reference chi2" (chi2 within 2x of the reference) was used as a proxy for a fit that
reaches the reference solution. K11b checks the state itself.

Method. Same 22 objects, same K6b ensemble (seed 1), same 10 random candidates per object (rng seed 7), same damped
Gauss-Newton fit on the same thinned scoring set. For each fit the final state is compared with the state of the same fit
started at the global reference (the optimum of this objective, y_fit_ref). A fit "reaches the solution" if the position
error is <= 1% of the heliocentric distance and the velocity error is <= 1% of the heliocentric speed at T0 (loose
variant: 10%, as in K10). The aggregate script is run/agg_e2e_state.py.

Predictions (made before the run, from the K11 chi2 counts).
P1. Fewer fits reach the solution (1%) than ended within 2x of the reference chi2 (156 of 217); I expect 100 to 150.
P2. The number of objects with at least 7 of 10 fits reaching the solution is 11 to 15 (it was 16 for chi2).
P3. The number of objects with at least 1 of 10 fits reaching the solution is 17 to 20 (it was 20).

Refutation condition for the claim that V2 has pre-filter value over random selection in this setting. It is refuted if at
least 16 of 22 objects have at least 1 of 10 random fits reaching the solution at 1% (16 is the number of objects where V2
keeps the reference in the top 22). If fewer than 16 objects qualify, random selection does not match V2 on this criterion,
with the caveat that the two success definitions differ (rank of the reference against a fit reaching the solution).
