#!/bin/bash
# Push the redistribution kernels (id, ho_bent, ho_bypass, solver) to the account the Kaggle CLI is logged in as,
# retrying while Kaggle's 2-session limit or the weekly GPU quota blocks a push. Datasets must already exist
# (ae646-redistribution-code, ae646-spe10-model2). Usage: bash kaggle/redistribution/push_queue.sh <username> [kernels...]
U=$1; shift; K=$HOME/tools/kaggle-venv/bin/kaggle; H=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d)
pending=${*:-"id ho_bent ho_bypass solver"}
while [ -n "$pending" ]; do
  n=${pending%% *}; mkdir -p $W/$n; cp $H/$n/kaggle_$n.py $W/$n/; sed "s/__USER__/$U/g" $H/$n/kernel-metadata.json > $W/$n/kernel-metadata.json
  out=$($K kernels push -p $W/$n 2>&1 | tail -1); echo "$(date +%H:%M) $n: $out"
  if [[ $out == *successfully* ]]; then pending=${pending#$n}; pending=${pending# }; else sleep 600; fi
done
