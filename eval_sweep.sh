#!/usr/bin/env bash
# Fase A — barrido de checkpoints: evalúa varios checkpoints de PPO y DDQN
# (1 seed) y reporta views_to_80 / coverage para elegir el mejor de cada uno.
# Requiere el octomap corriendo (run_octomap_supervised.sh).
#
# Sin `set -u` (isaaclab.sh sourcea setup_conda_env.sh que usa $ZSH_VERSION).

cd "${NBV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source ${CONDA_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh
conda activate env_isaaclab
source ./setup_ros_env.sh

ISAAC=${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh
SCRIPT=scripts/skrl/eval_greedy_ddqn.py
COMMON="--enable_cameras --headless --num_envs 4 --max-movements 12 --realistic-fov --marginal-ig --cylinder-radius 1.0 --domain-randomization"
PPO_TASK=Template-Nbv-PpoCat-Direct-v0;  PPO_AGENT=skrl_ppo_v9_cfg_entry_point
DDQN_TASK=Template-Nbv-Ddqn-Direct-v0;   DDQN_AGENT=skrl_ddqn_v3_cfg_entry_point
PPO_CKDIR=logs/skrl/PPOv9_octreefix/2026-07-08_21-01-32_ppo_v9_torch/checkpoints
DDQN_CKDIR=logs/skrl/DDQNv3_octreefix/2026-07-09_14-22-42_ddqn_v3_torch/checkpoints

OUT=/tmp/evalsweep
mkdir -p "$OUT/logs"
RES="$OUT/sweep_results.tsv"
echo -e "algo\tcheckpoint\tviews_to_80\tviews_to_90\tcov_termination\tcov_view5\tcov_auc\tstatus" > "$RES"
SEED=42

run_one () {
  local algo="$1" task="$2" agent="$3" ckpt="$4" extra="$5"
  local name="${algo}_$(basename "$ckpt" .pt)"
  local log="$OUT/logs/${name}.log"
  echo "=== [$(date '+%H:%M:%S')] EVAL ${name} ==="
  timeout 900 "$ISAAC" -p "$SCRIPT" --task "$task" --agent "$agent" $extra \
       --checkpoint "$ckpt" $COMMON --seed "$SEED" > "$log" 2>&1
  local rc=$?
  # extraer métricas del bloque de reporte
  local v80 v90 covt cov5 auc
  v80=$(grep "episode/views_to_80" "$log" | tail -1 | awk '{print $NF}')
  v90=$(grep "episode/views_to_90" "$log" | tail -1 | awk '{print $NF}')
  covt=$(grep "episode/coverage_at_termination" "$log" | tail -1 | awk '{print $NF}')
  cov5=$(grep "episode/coverage_at_view5" "$log" | tail -1 | awk '{print $NF}')
  auc=$(grep "episode/coverage_auc" "$log" | tail -1 | awk '{print $NF}')
  local status="OK"; [ $rc -ne 0 ] && status="FAIL(rc=$rc)"
  [ -z "$v80" ] && status="NO_METRICS"
  echo -e "${algo}\t$(basename "$ckpt")\t${v80:-NA}\t${v90:-NA}\t${covt:-NA}\t${cov5:-NA}\t${auc:-NA}\t${status}" >> "$RES"
  echo "=== [$(date '+%H:%M:%S')] END ${name} v80=${v80:-NA} status=${status} ==="
  # limpiar hijos huérfanos (evita retener VRAM en la siguiente corrida)
  pkill -9 -f "eval_greedy_ddqn.py" 2>/dev/null
  pkill -9 -f "semantic_seg_proxy.py" 2>/dev/null
  pkill -9 -f "getrle_proxy" 2>/dev/null
  sleep 4
}

# PPO (modo desplegable = --stochastic)
for C in 100000 125000 150000; do
  run_one ppo "$PPO_TASK" "$PPO_AGENT" "$PPO_CKDIR/agent_${C}.pt" "--stochastic"
done
run_one ppo "$PPO_TASK" "$PPO_AGENT" "$PPO_CKDIR/best_agent.pt" "--stochastic"

# DDQN (greedy = sin flag)
for C in 100000 150000 200000; do
  run_one ddqn "$DDQN_TASK" "$DDQN_AGENT" "$DDQN_CKDIR/agent_${C}.pt" ""
done
run_one ddqn "$DDQN_TASK" "$DDQN_AGENT" "$DDQN_CKDIR/best_agent.pt" ""

echo "=== SWEEP DONE $(date '+%H:%M:%S') ==="
column -t "$RES"
touch "$OUT/SWEEP_DONE"
