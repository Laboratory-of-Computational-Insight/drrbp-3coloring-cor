# Steiner hit-the-target confirmation (frozen 2026-12-07, before any fresh-seed call)

## Why
The exploratory run (Dan's full suite, message seeds 101/202, 657 instance-seeds; summary in
results/summary_steiner_hits_full.txt) suggested that the full portfolio reaches the best known value
more often than published MSGSTEINER on two hard families, H and i640. Those two families were picked
after seeing the results. This run tests that claim on data the choice could not have seen.

## Data
- H (14) and i640 (100): the original DIMACS-11 PCSPG archives (prize versions made by I. Biazzo,
  MSGSTEINER's first author; H is the family of the original paper's H comparison). Fresh message
  seeds 303 and 404 (seeds 101/202 were the exploratory ones).
- H2 (14): DIMACS-11 PCSPG-H2.zip, the same hypercube construction by the same author with different
  random weights (sha256 dbfc3e84df916584c7caed6d13b2cdd955c398be13082556ce96e454e87a1bb2). Never run
  before by us or by Dan. Seeds 303 and 404.

## Arms (one task = instance x seed s; same machine, single-thread calls, Dan's invoke and cleanup)
- NS, published at its own settings: native rho=1e-5, no damping, unrooted, message seed s.
  Scored raw and after the same <=5-pass completion.
- OURS, full portfolio (unchanged from the exploratory run): four unrooted runs, damping 0.5,
  rho 1e-5, 1e-4, 1e-3, 3e-3, message seeds s..s+3, each completed. Time T = sum of the four.
- Equal-time native control: NS, then native rho=1e-3 calls (NF unrooted seed s, then N_j rooted at
  NF's root, seeds s+1, s+2, ...), each completed, added in order while the total stays <= T.
  NS and OURS run in a seeded random order; the control's extra calls run last.
- Stopping, depth D=30, perturbation 1e-6, instance seed 123: Dan's settings, unchanged.

## Score
Target per instance = the best completed objective found by any call on that instance in any of our
runs (exploratory and fresh; all arms). Hit = objective <= target + 1e-7 |target|.

## Tests (exact two-sided sign test on discordant instance-seeds)
1. Primary: OURS vs equal-time native control, pooled over H, H2 and i640 fresh seeds.
2. Per family: i640 fresh; hypercubes (H fresh + H2).
3. Secondary: OURS vs NS (+completion) and vs NS raw.
4. Descriptive (added 22:05 on 2026-12-07, after launch, before any fresh result was read): split H and
   i640 instances by whether NS (+completion) missed the target in at least one exploratory seed
   (101/202); report OURS - NS hit rates on the fresh seeds in each group.
All families and all instance-seeds are reported, wins and losses. Nothing is dropped after the run.
No parameter of any arm is changed after this file is written.
