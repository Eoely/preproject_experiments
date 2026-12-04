#!/bin/bash
# After the training array: fetch the runs from IDUN, run the surface analyses on every
# embedding set, compute the similarity agreement, and summarise. Run from the vae folder.
#   bash scripts/run_analyses.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="conda run -n dl_mouse_human python"
ARMS=(paper repo paper_literal)
SEEDS=(0 1 2 3 4)
SHIPPED=../existing_repos/dl_mouse_human/data/mouse_human/vae_emb
PARALLEL=${PARALLEL:-2}  # each surface.py run peaks at a few GB (expression matrices for the PCA step)

# 1. Fetch embeddings, logs and metrics (checkpoints stay on IDUN).
for arm in "${ARMS[@]}"; do
  rsync -az --exclude '*.ckpt' "login-node:/cluster/work/tristana/vae_retrain/runs.ign/$arm" runs.ign/
done
rsync -az login-node:/cluster/work/tristana/vae_retrain/runs.ign/logs runs.ign/
for arm in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
  test -f "runs.ign/$arm/seed$s/metrics.json" || { echo "missing runs.ign/$arm/seed$s/metrics.json"; exit 1; }
done; done

# 2. Surface analyses (shipped and genes were run when the pipeline was checked; redo if absent).
jobs_list=()
test -f runs.ign/analysis/shipped/results.json || jobs_list+=("shipped|$SHIPPED")
test -f runs.ign/analysis/genes/results.json || jobs_list+=("genes|genes")
for arm in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
  jobs_list+=("${arm}_s${s}|runs.ign/$arm/seed$s/encoding" "${arm}_s${s}_mu|runs.ign/$arm/seed$s/encoding_mu")
done; done
mkdir -p runs.ign/analysis_logs
printf '%s\n' "${jobs_list[@]}" | xargs -P "$PARALLEL" -I{} bash -c '
  name=${1%%|*}; src=${1#*|}
  if [ -f runs.ign/analysis/$name/results.json ]; then echo "skip $name"; exit 0; fi
  '"$PY"' scripts/surface.py --features "$src" --out runs.ign/analysis/$name --no-figures \
     > runs.ign/analysis_logs/$name.log 2>&1 && echo "done $name" || { echo "FAILED $name"; exit 1; }
' _ {}

# 3. Similarity agreement over all sets.
sets=("shipped=$SHIPPED")
for arm in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
  sets+=("${arm}_s${s}=runs.ign/$arm/seed$s/encoding" "${arm}_s${s}_mu=runs.ign/$arm/seed$s/encoding_mu")
done; done
sets+=("genes=genes")
$PY scripts/compare.py --out results/similarity_agreement.json "${sets[@]}" > runs.ign/analysis_logs/compare.log 2>&1

# 4. Summary.
$PY scripts/summarize.py
