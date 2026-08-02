#!/usr/bin/env bash
# Supervisor del semantic_octomap_node.
# Motivo: el nodo C++ se cae solo a mitad de entrenamiento/sweep (segfault; no es
# OOM del sistema). Sin supervisión, el getrle_proxy cuelga y el training se
# congela. Este wrapper: (1) relanza el octomap si muere, (2) guarda stdout/stderr
# en logs persistentes (para capturar por fin el stack del crash), (3) habilita
# core dumps. Crear el archivo STOP en el LOGDIR para terminar limpio.
#
# Uso:  ./run_octomap_supervised.sh [num_envs]   (default 4, igual que el training)

set -o pipefail

NUM_ENVS="${1:-4}"
# Resolución del octree y rango. Default 0.05 m (escala de sim, planta ~3 m).
# Para despliegue (planta ~20 cm) pasar 0.003 y rango 2.0:
#   ./run_octomap_supervised.sh 4 0.003 2.0
RESOLUTION="${2:-0.05}"
MAXRANGE="${3:-10.0}"
LOGDIR=${NBV_ROOT:-$HOME/NBV/NBV_PPO}/logs/octomap_supervisor
mkdir -p "$LOGDIR"
rm -f "$LOGDIR/STOP"

# Core dumps por si vuelve a segfaultear (quedan en cwd via core_pattern/apport).
ulimit -c unlimited 2>/dev/null || true

# Entorno ROS 2 Jazzy del sistema (NO el rclpy interno de Isaac) + overlay del workspace.
source /opt/ros/jazzy/setup.bash
source ${NBV_OCTREE_WS:-$HOME/workspaces/octree/active-vision}/install/setup.bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
unset FASTRTPS_DEFAULT_PROFILES_FILE

echo "[supervisor] octomap num_envs=$NUM_ENVS res=$RESOLUTION max_range=$MAXRANGE logdir=$LOGDIR" | tee -a "$LOGDIR/supervisor.log"

i=0
while true; do
  i=$((i+1))
  ts=$(date '+%Y-%m-%d_%H-%M-%S')
  log="$LOGDIR/octomap_${ts}_run${i}.log"
  echo "[supervisor] $(date '+%H:%M:%S') START run#$i -> $log" | tee -a "$LOGDIR/supervisor.log"

  ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py \
       num_envs:="$NUM_ENVS" rviz:=false \
       resolution:="$RESOLUTION" max_range:="$MAXRANGE" raycast_range:="$MAXRANGE" > "$log" 2>&1
  rc=$?

  echo "[supervisor] $(date '+%H:%M:%S') octomap EXITED rc=$rc (run#$i). Últimas líneas:" \
       | tee -a "$LOGDIR/supervisor.log"
  tail -n 15 "$log" | sed 's/^/[supervisor]   /' | tee -a "$LOGDIR/supervisor.log"

  if [ -f "$LOGDIR/STOP" ]; then
    echo "[supervisor] STOP presente -> saliendo." | tee -a "$LOGDIR/supervisor.log"
    break
  fi
  echo "[supervisor] reiniciando en 3s..." | tee -a "$LOGDIR/supervisor.log"
  sleep 3
done
