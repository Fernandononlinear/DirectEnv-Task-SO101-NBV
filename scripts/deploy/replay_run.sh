#!/usr/bin/env bash
# =============================================================================
# replay_run.sh — Reproduce el rosbag de una corrida NBV en RViz.
# Se ve EXACTAMENTE como en vivo (octree en cubos de voxel, brazo, nubes).
#
# Uso:   ./scripts/deploy/replay_run.sh outputs/real_runs/<corrida>   [--loop]
#
# Requiere que la corrida se haya hecho con --record_bag.
# NO lo corras con el stack en vivo (chocaría el /tf del bag con el real).
# =============================================================================
# OJO: sin 'set -u' — el setup.bash de ROS referencia variables sin definir
# (AMENT_TRACE_SETUP_FILES) y '-u' lo rompe.
set -o pipefail
RUN="${1:?uso: replay_run.sh <carpeta_de_la_corrida> [--loop]}"
LOOP="${2:-}"
BAG="$RUN/rosbag"
if [ ! -d "$BAG" ]; then
    echo "[ERROR] No hay rosbag en $BAG (¿corriste el NBV con --record_bag?)"
    exit 1
fi

unset PYTHONPATH LD_LIBRARY_PATH CYCLONEDDS_URI 2>/dev/null || true
source /opt/ros/jazzy/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
NBV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RVIZ="$NBV_ROOT/scripts/deploy/nbv_experiment.rviz"

echo "Reproduciendo $BAG"
echo "RViz: Fixed Frame = base_link. Displays: RobotModel, MarkerArray "
echo "      (/semantic_octomap_0/semantic_markers), PointCloud2 (/nbv/plant_pointcloud)."
if [ -f "$RVIZ" ]; then
    rviz2 -d "$RVIZ" >/dev/null 2>&1 &
else
    rviz2 >/dev/null 2>&1 &
fi
sleep 3
# tf_static/robot_description son latched → override de QoS para que RViz los tome.
ros2 bag play "$BAG" $LOOP \
    --qos-profile-overrides-path <(cat <<'YAML'
/tf_static:
  durability: transient_local
  history: keep_last
  depth: 1
/robot_description:
  durability: transient_local
  history: keep_last
  depth: 1
/semantic_octomap_0/semantic_markers:
  durability: transient_local
  history: keep_last
  depth: 1
YAML
)
