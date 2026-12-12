Local CPU-only pilot
====================

Hardware checked: Apple arm64, 10 logical CPUs, 64 GiB RAM.
Concurrency: two independent instances; each native solve uses one thread.
No cluster/GPU runs and no system-wide dependency installation.

Build
-----
python3 build_native.py

Boost 1.85 source is stored locally and verified against its official
SHA256. The build uses the already installed Homebrew OpenMP runtime.
The authors' downloaded source files remain unchanged. Compiler/linker
flags and build logs are in build/ and logs/.

Stages
------
python3 local_pilot.py smoke
python3 local_pilot.py development --workers 2
python3 local_pilot.py heldout --workers 2
python3 summarize_pilot.py

The 16 tiny tests independently enumerate rooted optima on 5--8 vertices
and verify the returned tree. Development uses 20 generated instances plus
8 public K/P benchmarks. Held-out evaluation uses 40 independently generated
instances plus the other 26 public K/P benchmarks, for 66 inputs.
The public split is based only on a fixed hash of the instance names.

This is a first restart-allocation screen, not a complete reproduction of
the 2012 computational study and not a test of our entire coloring solver.
No new damping or repair has been added to the Steiner equations.

Problem scope
-------------
A native root-selection run is performed once per instance and frozen
across configurations. The main screen is conditional on that root and
a depth limit of 30. It is NOT an unrooted-optimality comparison.
Root-selection time is recorded separately and is common setup.
Disconnected input graphs retain all prizes: omitted components still
contribute penalties to the objective.

Generated graphs are G(n, 8/(n-1)), n=100,400,1000; edge costs in {1,2,4}
and uniform vertex prizes scaled by 1.2,2,3. This is an explicitly defined
paper-inspired generator, not the authors' original instances or seeds.

Configurations
--------------
Development selects a single rate from 0.0001,0.0003,0.001,0.003, prioritizing
verified feasible outputs then relative objective quality.
Held-out configurations are:
* Native early stopping with that rate and a 1,000-iteration CAP.
* One fixed-length run of 1,000 updates with that rate.
* Four fixed-length runs of 250 updates at the same rate.
* Four fixed-length runs of 250 updates, one per candidate rate.

Fixed-length runs use the native CLI tolerance/decision parameters to
disable early termination; this is a declared experimental protocol,
not the solver's default stopping behavior. Native early-stop time is
not treated as equal actual work merely because it has the same cap.
All methods retain the native best-incumbent mechanism.
The verifier checks edges, connectivity, acyclicity, depth and objective.
Noncompliant output is recorded, not silently repaired or accepted.
Structural PCST cost is also retained for depth-violating tree outputs,
so depth-model violations are distinguishable from disconnected outputs.

The restart screen tests total allocated update work, not wall-clock
parity. Timings include child-process startup; all restarts are serial
within one instance, even though two different instances run concurrently.

Interpretation
--------------
Score final feasible objective, not convergence alone. Wins/ties/losses
prefer feasibility, then objective. Report validity counts as well as
objective changes on pairs valid under both methods. The uncertainty
intervals are descriptive instance-resampling summaries of a small screen.
Do not add performance claims to the paper until a confirmed held-out
effect is followed up under equal wall-clock budgets and native baselines.

Reuse and redistribution
-----------------------
Downloaded source license files contain differing notices; the top-level
distribution has restrictive institutional/noncommercial terms. Do not
redistribute the vendor directory without clearing the applicable terms.
