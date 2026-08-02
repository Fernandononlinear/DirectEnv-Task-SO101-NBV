#!/usr/bin/env bash
# Entrenamiento DDQN a ESCALA DE DESPLIEGUE (sim2real).
# La planta se escala a ~20 cm (--deploy-scale 0.063) y el cilindro de viewpoints se
# fija a la geometría alcanzable del SO-ARM100 (R=0.35 m, alturas 0.02-0.25 m), con
# GT×scale y coverage/voxel a 3 mm. Objetivo: que la política transfiera al robot real
# sin readaptación de escala. NO regenera el dataset (el scale del USD es uniforme).
#
# Requiere el octomap corriendo a la resolución de despliegue (3 mm) en otra terminal:
#   ./run_octomap_supervised.sh 4 0.003 2.0
#
# Uso:
#   ./run_deploy_ddqn.sh [max_iterations]
# Sin max_iterations => corrida completa (timesteps del agent.yaml).
# Con max_iterations pequeño (p.ej. 5) => smoke test.

ALGO=ddqn
MAXIT="${1:-}"

cd "${NBV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source ${CONDA_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh
conda activate env_isaaclab
source ./setup_ros_env.sh

ISAAC=${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh
SCRIPT=scripts/skrl/train.py

TASK=Template-Nbv-Ddqn-Direct-v0
AGENT=skrl_ddqn_v3_cfg_entry_point
RUNNAME=DDQNv3_deploy20cm

# Igual que run_retrain.sh pero SIN --cylinder-radius (lo fija apply_deploy_scale a 0.35)
# y CON --deploy-scale.
COMMON="--enable_cameras --headless --num_envs 4 --max-movements 12 --realistic-fov --marginal-ig --domain-randomization --deploy-scale 0.063"

EXTRA=""
if [ -n "$MAXIT" ]; then
  EXTRA="--max_iterations $MAXIT"
  if [ "$MAXIT" -lt 200 ]; then RUNNAME="${RUNNAME}_smoke"; fi
fi

echo "=== [$(date '+%H:%M:%S')] DEPLOY-TRAIN $ALGO run-name=$RUNNAME extra='$EXTRA' ==="
exec "$ISAAC" -p "$SCRIPT" --task "$TASK" --agent "$AGENT" --run-name "$RUNNAME" $COMMON $EXTRA
