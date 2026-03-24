#!/bin/bash
# Phase 3: Capacity Ablation Experiment
#
# Hypothesis: The Conv-VAE with 32 base channels has too much capacity
# for feature arrangement to matter. Reducing capacity should make
# locality-aware arrangements (B3b, B5) outperform random (B0).
#
# Tests base_channels in {4, 8, 16, 32} with methods B0, B3b, B5.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

source /home/users/chensj16/s/venvs/dl2025/.venv/bin/activate

COMMON_ARGS="--dataset pbmc3k --epochs 200 --batch_size 256 --lr 1e-3 \
  --latent_dim 32 --embed_dim 64 --tau_init 1.0 --tau_min 0.1 --tau_decay 0.98 \
  --use_gumbel --lam_schedule tau_linear --lam_max 0.05 \
  --num_sinkhorn_iters 10 --perm_lr_factor 1.0 \
  --affinity_scale 1.0 --no_spectral_init --embed_init_scale 1.0 \
  --decoder_activation sigmoid --seed 42"

for BC in 4 8 16 32; do
  OUTDIR="results/phase3_capacity/bc${BC}"
  echo ""
  echo "============================================================"
  echo "  base_channels=$BC"
  echo "============================================================"

  # B0: Random baseline
  echo "  Running B0 (random) with base_channels=$BC ..."
  python experiments/run_experiment.py \
    $COMMON_ARGS --method B0 --base_channels $BC \
    --output_dir "$OUTDIR/" 2>&1 | tail -5

  # B3b: UMAP (best feature proximity from Phase 2)
  echo "  Running B3b (UMAP) with base_channels=$BC ..."
  python experiments/run_experiment.py \
    $COMMON_ARGS --method B3b --base_channels $BC \
    --output_dir "$OUTDIR/" 2>&1 | tail -5

  # B5: Sinkhorn (learnable)
  echo "  Running B5 (Sinkhorn) with base_channels=$BC ..."
  python experiments/run_experiment.py \
    $COMMON_ARGS --method B5 --base_channels $BC \
    --output_dir "$OUTDIR/" 2>&1 | tail -5

  echo "  base_channels=$BC complete."
done

echo ""
echo "============================================================"
echo "  Phase 3 complete. Results in results/phase3_capacity/"
echo "============================================================"

# Print summary table
python -c "
import json, os

print()
print(f'{\"BC\":>4} | {\"Method\":>6} | {\"MSE\":>10} | {\"R²\":>10} | {\"Prox\":>8} | {\"Sparsity\":>8} | {\"Params\":>10}')
print('-' * 75)

for bc in [4, 8, 16, 32]:
    d = f'results/phase3_capacity/bc{bc}'
    for m in ['B0', 'B3b', 'B5']:
        summary_path = os.path.join(d, 'pbmc3k', 'summary.json')
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                data = json.load(f)
            if m in data.get('methods', {}):
                met = data['methods'][m]
                mse = met.get('mse', met.get('mse_mean', 'N/A'))
                r2 = met.get('mean_r2', met.get('mean_r2_mean', 'N/A'))
                prox = met.get('feature_proximity', met.get('feature_proximity_mean', 'N/A'))
                sp = met.get('perm_sparsity', '')
                mse_s = f'{mse:.6f}' if isinstance(mse, float) else str(mse)
                r2_s = f'{r2:.6f}' if isinstance(r2, float) else str(r2)
                prox_s = f'{prox:.2f}' if isinstance(prox, float) else str(prox)
                sp_s = f'{sp:.4f}' if isinstance(sp, float) else str(sp)
                print(f'{bc:>4} | {m:>6} | {mse_s:>10} | {r2_s:>10} | {prox_s:>8} | {sp_s:>8} |')
"
