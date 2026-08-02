#!/usr/bin/env bash
# Re-entrenamiento sobre el entorno con el octree CORREGIDO (fix de padding rgb en
# _publish_pointcloud_world). Requiere el octomap ya corriendo:
#   ./run_octomap_supervised.sh 4     (en otra terminal / background)
#
# Uso:
#   ./run_retrain.sh ppo   [max_iterations]
#   ./run_retrain.sh ddqn  [max_iterations]
# Sin max_iterations => corrida completa (usa timesteps del agent.yaml, 500k).
# Con max_iterations pequeño (p.ej. 5) => smoke test.
#
# NOTA: sin `set -u` — isaaclab.sh sourcea setup_conda_env.sh que referencia
# $ZSH_VERSION sin guardas y falla bajo nounset.

ALGO="${1:?uso: run_retrain.sh <ppo|ddqn> [max_iterations]}"
MAXIT="${2:-}"

cd "${NBV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source ${CONDA_ROOT:-$HOME/anaconda3}/etc/profile.d/conda.sh
conda activate env_isaaclab
source ./setup_ros_env.sh

ISAAC=${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh
SCRIPT=scripts/skrl/train.py

COMMON="--enable_cameras --headless --num_envs 4 --max-movements 12 --realistic-fov --marginal-ig --cylinder-radius 1.0 --domain-randomization"

case "$ALGO" in
  ppo)
    TASK=Template-Nbv-PpoCat-Direct-v0
    AGENT=skrl_ppo_v9_cfg_entry_point
    RUNNAME=PPOv9_octreefix
    ;;
  ddqn)
    TASK=Template-Nbv-Ddqn-Direct-v0
    AGENT=skrl_ddqn_v3_cfg_entry_point
    RUNNAME=DDQNv3_octreefix
    ;;
  ddpg)
    TASK=Template-Nbv-Ddpg-Direct-v0
    AGENT=skrl_ddpg_cfg_entry_point
    RUNNAME=DDPG_octreefix
    ;;
  *) echo "algo desconocido: $ALGO (usa ppo|ddqn)"; exit 2;;
esac

EXTRA=""
if [ -n "$MAXIT" ]; then
  EXTRA="--max_iterations $MAXIT"
  # sufijo _smoke solo para corridas cortas de validación (<200 iter);
  # las corridas largas de re-entrenamiento conservan el run-name limpio.
  if [ "$MAXIT" -lt 200 ]; then RUNNAME="${RUNNAME}_smoke"; fi
fi

echo "=== [$(date '+%H:%M:%S')] RETRAIN $ALGO run-name=$RUNNAME extra='$EXTRA' ==="
exec "$ISAAC" -p "$SCRIPT" --task "$TASK" --agent "$AGENT" --run-name "$RUNNAME" $COMMON $EXTRA
