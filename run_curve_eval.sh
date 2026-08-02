#!/usr/bin/env bash
# Eval barrido: curva cobertura-vs-vista, 6 estrategias x 3 seeds = 18 corridas.
# NOTA: sin `set -u` — isaaclab.sh sourcea setup_conda_env.sh que referencia
# $ZSH_VERSION sin guardas y falla bajo nounset.

cd "${NBV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source ${CONDA_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh
conda activate env_isaaclab
source ./setup_ros_env.sh

export CURVE_OUT_DIR=/tmp/evalcurve
mkdir -p "$CURVE_OUT_DIR/logs"

ISAAC=${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh
SCRIPT=scripts/skrl/eval_greedy_ddqn.py
PPO150K=logs/skrl/PPOv9/2026-07-01_17-33-25_ppo_v9_torch/checkpoints/agent_150000.pt
PPO500K=logs/skrl/PPOv9/2026-07-01_17-33-25_ppo_v9_torch/checkpoints/agent_500000.pt
DDQN200K=logs/skrl/DDQNv3/2026-07-05_16-18-37_ddqn_v3_torch/checkpoints/agent_200000.pt

COMMON="--enable_cameras --headless --num_envs 4 --max-movements 12 --realistic-fov --marginal-ig --cylinder-radius 1.0 --domain-randomization"

PPO_TASK=Template-Nbv-PpoCat-Direct-v0
PPO_AGENT=skrl_ppo_v9_cfg_entry_point
DDQN_TASK=Template-Nbv-Ddqn-Direct-v0
DDQN_AGENT=skrl_ddqn_v3_cfg_entry_point

RESULTS=/tmp/evalcurve/logs/results.tsv
echo -e "strategy\tseed\tstatus\tseconds\tlog" > "$RESULTS"

run_one () {
  local name="$1"; local seed="$2"; shift 2
  local log="/tmp/evalcurve/logs/${name}_s${seed}.log"
  echo "=== [$(date '+%H:%M:%S')] START ${name} seed=${seed} ==="
  local t0=$(date +%s)
  "$ISAAC" -p "$SCRIPT" "$@" --seed "$seed" > "$log" 2>&1
  local rc=$?
  local t1=$(date +%s)
  local dur=$((t1 - t0))
  local status="OK"
  [ $rc -ne 0 ] && status="FAIL(rc=$rc)"
  # verificar que el print de volcado aparece
  if ! grep -q "Curva cobertura volcada" "$log"; then
    [ "$status" = "OK" ] && status="NO_CSV"
  fi
  echo -e "${name}\t${seed}\t${status}\t${dur}\t${log}" >> "$RESULTS"
  echo "=== [$(date '+%H:%M:%S')] END   ${name} seed=${seed} status=${status} ${dur}s ==="
}

for S in 42 123 7; do
  run_one ppo150k    "$S" --task "$PPO_TASK"  --agent "$PPO_AGENT"  --stochastic     --checkpoint "$PPO150K"  $COMMON
  run_one ddqn200k   "$S" --task "$DDQN_TASK" --agent "$DDQN_AGENT"                  --checkpoint "$DDQN200K" $COMMON
  run_one random     "$S" --task "$PPO_TASK"  --agent "$PPO_AGENT"  --random-policy  --checkpoint "$PPO500K"  $COMMON
  run_one sweep      "$S" --task "$PPO_TASK"  --agent "$PPO_AGENT"  --trajectory sweep  --checkpoint "$PPO500K" $COMMON
  run_one spiral     "$S" --task "$PPO_TASK"  --agent "$PPO_AGENT"  --trajectory spiral --checkpoint "$PPO500K" $COMMON
  run_one rings      "$S" --task "$PPO_TASK"  --agent "$PPO_AGENT"  --trajectory rings  --checkpoint "$PPO500K" $COMMON
done

echo "=== ALL DONE $(date '+%H:%M:%S') ==="
touch /tmp/evalcurve/logs/ALL_DONE
