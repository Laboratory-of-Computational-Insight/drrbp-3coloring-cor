#!/bin/sh
# Re-run a resumable command until it exits 0 (GPU processes occasionally die with a CUDA error).
for i in $(seq 1 40); do
  "$@" && exit 0
  echo "retry $i after failure" >&2
  sleep 15
done
exit 1
