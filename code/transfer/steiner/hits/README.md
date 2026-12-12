# Steiner runs scored as hit or miss (paper Appendix E.4; Tables 12 and E.21)

Each MSGSTEINER or DRR-BP run is scored by whether its completed tree reaches the best known value
of its input. Target = the lowest objective that any of our runs found for that input, exploratory
and confirmation. Hit = objective <= target + 1e-7 |target|. `STEINER_CONFIRM_PROTOCOL.md` records
the confirmation run. It was written before the run's first call.

## Files
| file | role |
|---|---|
| `steiner_offline.py` | re-scores the saved trees of the cluster full-suite run (seeds 101, 202) after completion |
| `shared_root.py` | exploratory native fast calls (NF, N1, N2, ...) for the equal-time control, run on a second machine |
| `fill_missing.py` | completes the 15 input-seed records missing from the cluster run, from the run operator's report: on 11 inputs the missing seed had the same results as the stored one (copied); i640-224 and i640-323 tied on every arm |
| `steiner_hits.py` | exploratory hit rates, equal-time control, sign tests, miss gaps (all eight families) |
| `prep_h2.py` | converts the DIMACS PCSPG-H2 archive (held out) to the suite format |
| `steiner_confirm.py` | confirmation run: seeds 303, 404 on H, i640 and H2, every arm on one machine |
| `steiner_confirm_summary.py` | confirmation tests 1-4 from the protocol, plus one post hoc split by time |
| `results/explore_offline.jsonl.gz` | output of `steiner_offline.py` (657 measured input-seeds) |
| `results/explore_offline_filled.jsonl.gz` | the same completed by `fill_missing.py` (672); read by `paper/steiner_summary.py` |
| `results/explore_shared_root.tar.gz` | per-instance records of `shared_root.py` |
| `results/explore_cluster_light.tar.gz` | the cluster run's records, reduced to the objectives and times these scripts read |
| `results/confirm_instances.tar.gz` | per-instance records of `steiner_confirm.py` (every call's objective and time) |
| `results/explore_targets.json`, `results/final_targets.json` | targets before and after the confirmation runs |
| `results/summary_steiner_hits.txt`, `results/summary_steiner_confirm.txt` | the outputs Tables 12 and E.21 are copied from |

## Reproduce the tables from the stored records
```bash
cd results && mkdir -p v && cd v
tar xzf ../explore_cluster_light.tar.gz && tar xzf ../explore_shared_root.tar.gz
tar xzf ../confirm_instances.tar.gz && gunzip -c ../explore_offline.jsonl.gz > full.jsonl
python3 ../../steiner_hits.py shared_root cluster_light full.jsonl --dump-targets explore_targets.json > /dev/null
python3 ../../steiner_confirm_summary.py confirm/fresh full.jsonl cluster_light explore_targets.json \
    --write-targets final_targets.json > summary_steiner_confirm.txt
python3 ../../fill_missing.py cluster_light full.jsonl shared_root cluster_filled full_filled.jsonl
python3 ../../steiner_hits.py shared_root cluster_filled full_filled.jsonl --targets final_targets.json \
    > summary_steiner_hits.txt
```
Table E.21 takes its rows from `summary_steiner_hits.txt` (all 672 input-seeds), scored against
the final targets. The confirmation's targets and protocol split use the 657 measured records; Table 12 (confirmation) takes its rows from `summary_steiner_confirm.txt`.

## Rerun the confirmation
This needs the MSGSTEINER build and the suite from `code/transfer/steiner`, plus the DIMACS-11
`PCSPG-H2.zip` (SHA-256 `dbfc3e84df916584c7caed6d13b2cdd955c398be13082556ce96e454e87a1bb2`).
`--hist` (the full cluster records) only sets the order in which tasks run.
```bash
python3 -I prep_h2.py ../ PCSPG-H2.zip h2_suite
nice -n 10 python3 steiner_confirm.py ../ fresh --suite ../full_suite:H,i640 --suite h2_suite:H2 \
    --seeds 303 404 --workers 14 [--hist CLUSTER_RECORDS]
```
The run took 356 CPU-hours (14 single-thread calls at a time on one 16-core machine, about 25 hours).
