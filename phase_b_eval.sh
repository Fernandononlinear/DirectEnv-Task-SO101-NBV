#!/usr/bin/env bash
# Fase B — eval final multi-seed de los MEJORES checkpoints + baselines, con volcado
# de curvas cobertura-por-vista. Requiere el octomap corriendo.
#
# Políticas (3 seeds: 42 123 7):
#   ppo100k    : PPO agent_100000  (ppo_sample, desplegable)   -> "PPO@100k"
#   ppoargmax  : PPO agent_100000  (ppo_argmax, greedy)        -> deploy-mode
#   ddqnbest   : DDQN best_agent   (greedy)                    -> candidato DDQN 1
#   ddqn100k   : DDQN agent_100000 (greedy)                    -> candidato DDQN 2
#   random / sweep / spiral / rings                            -> baselines
#
# Sin `set -u` (isaaclab.sh usa $ZSH_VERSION).

cd "${NBV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source ${CONDA_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh
conda activate env_isaaclab
source ./setup_ros_env.sh

ISAAC=${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh
SCRIPT=scripts/skrl/eval_greedy_ddqn.py
COMMON="--enable_cameras --headless --num_envs 4 --max-movements 12 --realistic-fov --marginal-ig --cylinder-radius 1.0 --domain-randomization"
PPO_TASK=Template-Nbv-PpoCat-Direct-v0;  PPO_AGENT=skrl_ppo_v9_cfg_entry_point
DDQN_TASK=Template-Nbv-Ddqn-Direct-v0;   DDQN_AGENT=skrl_ddqn_v3_cfg_entry_point
PPO_CK=logs/skrl/PPOv9_octreefix/2026-07-08_21-01-32_ppo_v9_torch/checkpoints/agent_100000.pt
DDQN_BEST=logs/skrl/DDQNv3_octreefix/2026-07-09_14-22-42_ddqn_v3_torch/checkpoints/best_agent.pt
DDQN_100K=logs/skrl/DDQNv3_octreefix/2026-07-09_14-22-42_ddqn_v3_torch/checkpoints/agent_100000.pt

export CURVE_OUT_DIR=/tmp/evalfinal
mkdir -p "$CURVE_OUT_DIR/curves" "$CURVE_OUT_DIR/logs"
RES="$CURVE_OUT_DIR/metrics.tsv"
echo -e "policy\tseed\tviews_to_80\tviews_to_90\tcov_termination\tcov_view3\tcov_view5\tcov_auc\tstatus" > "$RES"

run_one () {
  local tag="$1" mode="$2" task="$3" agent="$4" ckpt="$5" extra="$6" seed="$7"
  local log="$CURVE_OUT_DIR/logs/${tag}_s${seed}.log"
  echo "=== [$(date '+%H:%M:%S')] ${tag} seed=${seed} ==="
  timeout 900 "$ISAAC" -p "$SCRIPT" --task "$task" --agent "$agent" $extra \
       --checkpoint "$ckpt" $COMMON --seed "$seed" > "$log" 2>&1
  local rc=$?
  local v80 v90 covt cov3 cov5 auc
  v80=$(grep "episode/views_to_80" "$log" | tail -1 | awk '{print $NF}')
  v90=$(grep "episode/views_to_90" "$log" | tail -1 | awk '{print $NF}')
  covt=$(grep "episode/coverage_at_termination" "$log" | tail -1 | awk '{print $NF}')
  cov3=$(grep "episode/coverage_at_view3" "$log" | tail -1 | awk '{print $NF}')
  cov5=$(grep "episode/coverage_at_view5" "$log" | tail -1 | awk '{print $NF}')
  auc=$(grep "episode/coverage_auc" "$log" | tail -1 | awk '{print $NF}')
  local status="OK"; [ $rc -ne 0 ] && status="FAIL(rc=$rc)"; [ -z "$v80" ] && status="NO_METRICS"
  echo -e "${tag}\t${seed}\t${v80:-NA}\t${v90:-NA}\t${covt:-NA}\t${cov3:-NA}\t${cov5:-NA}\t${auc:-NA}\t${status}" >> "$RES"
  # renombrar la curva volcada (curve_<mode>_s<seed>.csv) a <tag>_s<seed>.csv
  if [ -f "$CURVE_OUT_DIR/curve_${mode}_s${seed}.csv" ]; then
    mv "$CURVE_OUT_DIR/curve_${mode}_s${seed}.csv" "$CURVE_OUT_DIR/curves/${tag}_s${seed}.csv"
  fi
  echo "=== [$(date '+%H:%M:%S')] END ${tag} s${seed} v80=${v80:-NA} ${status} ==="
  pkill -9 -f "eval_greedy_ddqn.py" 2>/dev/null
  pkill -9 -f "semantic_seg_proxy.py" 2>/dev/null
  pkill -9 -f "getrle_proxy" 2>/dev/null
  sleep 4
}

for S in 42 123 7; do
  run_one ppo100k   ppo_sample  "$PPO_TASK"  "$PPO_AGENT"  "$PPO_CK"    "--stochastic"          "$S"
  run_one ppoargmax ppo_argmax  "$PPO_TASK"  "$PPO_AGENT"  "$PPO_CK"    ""                      "$S"
  run_one ddqnbest  ddqn_greedy "$DDQN_TASK" "$DDQN_AGENT" "$DDQN_BEST" ""                      "$S"
  run_one ddqn100k  ddqn_greedy "$DDQN_TASK" "$DDQN_AGENT" "$DDQN_100K" ""                      "$S"
  run_one random    random      "$PPO_TASK"  "$PPO_AGENT"  "$PPO_CK"    "--random-policy"       "$S"
  run_one sweep     traj_sweep  "$PPO_TASK"  "$PPO_AGENT"  "$PPO_CK"    "--trajectory sweep"    "$S"
  run_one spiral    traj_spiral "$PPO_TASK"  "$PPO_AGENT"  "$PPO_CK"    "--trajectory spiral"   "$S"
  run_one rings     traj_rings  "$PPO_TASK"  "$PPO_AGENT"  "$PPO_CK"    "--trajectory rings"    "$S"
done

echo "=== PHASE B DONE $(date '+%H:%M:%S') ==="
column -t "$RES"
touch "$CURVE_OUT_DIR/PHASEB_DONE"
