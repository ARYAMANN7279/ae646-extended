#!/bin/bash
# Run the redistribution study on another Kaggle account.
# Uses whichever Kaggle account the CLI is logged in to (kaggle auth login --force), and checks it matches <username>.
# Usage: bash kaggle/redistribution/run_on_account.sh <kaggle-username>
set -e
U=$1; [ -z "$U" ] && { echo "usage: $0 <kaggle-username>"; exit 1; }
K=$HOME/tools/kaggle-venv/bin/kaggle; $K auth login 2>&1 | grep -qi "logged-in to Kaggle as \[$U\]" || { echo "CLI is not logged in as $U; run: $K auth login --force"; exit 1; }; H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd); W=$(mktemp -d)
mkdir -p $W/code $W/spe; cp $H/ae646_redistribution_code.tar.gz $W/code/; cp $R/data/spe10/por_perm_case2a.zip $W/spe/
echo "{\"title\": \"ae646-redistribution-code\", \"id\": \"$U/ae646-redistribution-code\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > $W/code/dataset-metadata.json
echo "{\"title\": \"ae646-spe10-model2\", \"id\": \"$U/ae646-spe10-model2\", \"licenses\": [{\"name\": \"other\"}]}" > $W/spe/dataset-metadata.json
$K datasets create -p $W/code; $K datasets create -p $W/spe
for d in code spe; do until $K datasets status $U/$( [ $d = code ] && echo ae646-redistribution-code || echo ae646-spe10-model2 ) | grep -q ready; do sleep 10; done; done
for n in solver id ho_bent ho_bypass; do
  mkdir -p $W/$n; cp $H/$n/kaggle_$n.py $W/$n/; sed "s/__USER__/$U/g" $H/$n/kernel-metadata.json > $W/$n/kernel-metadata.json
  until $K kernels push -p $W/$n 2>&1 | grep -q "successfully"; do echo "waiting for a free GPU session ($n)"; sleep 600; done
done
echo "all four pushed under $U; check with: $K kernels status $U/ae646-s19-id "
