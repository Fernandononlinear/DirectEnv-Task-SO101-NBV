#!/usr/bin/env bash
# Entrena el agente NBV con el algoritmo especificado.
# Uso: ./scripts/train_nbv.sh [PPO|DDPG|DDQN] [argumentos extra...]
# Ejemplos:
#   ./scripts/train_nbv.sh PPO --headless
#   ./scripts/train_nbv.sh PPO --headless --domain-randomization --num_envs 4
#
# Antes de correr, en otro terminal:
#   source /opt/ros/jazzy/setup.bash
#   source ~/workspaces/octree/active-vision/install/local_setup.bash
#   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
#   ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py num_envs:=4

ALG=${1:-PPO}
shift || true  # shift puede fallar si no hay argumentos

case $ALG in
  PPO)  TASK="Template-Nbv-Ppo-Direct-v0";  ALGO="PPO"  ;;
  DDPG) TASK="Template-Nbv-Ddpg-Direct-v0"; ALGO="DDPG" ;;
  DDQN) TASK="Template-Nbv-Ddqn-Direct-v0"; ALGO="DDQN" ;;
  *)
    echo "Algoritmo desconocido: '$ALG'"
    echo "Uso: $0 [PPO|DDPG|DDQN] [argumentos extra...]"
    exit 1
    ;;
esac

ISAACLAB_SH="${ISAACLAB_PATH:-$HOME/IsaacLab}/isaaclab.sh"
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "[train_nbv] Algoritmo: $ALGO  |  Tarea: $TASK"
exec "$ISAACLAB_SH" -p "$SCRIPT_DIR/scripts/skrl/train.py" \
    --task "$TASK" --algorithm "$ALGO" --enable_cameras "$@" \
    2> >(grep -Ev "getRenderSettings failed|IRenderSettings" >&2)
