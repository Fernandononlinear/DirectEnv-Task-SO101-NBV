#!/usr/bin/env bash
# =============================================================================
# launch_real_robot.sh — Arranque completo del sistema NBV en robot real
#
# Uso:
#   ./scripts/deploy/launch_real_robot.sh
#
# Prerequisitos (hacer UNA VEZ antes de la primera corrida):
#   1. conda activate env_isaaclab
#      python scripts/deploy/export_policy.py
#      conda deactivate
#   2. Medir posición de la planta → editar PLANT_POS_X/Y/Z abajo
#   3. Medir workspace real del brazo → editar CYLINDER_RADIUS / HEIGHT_MAX
#   4. Verificar que el LiDAR publica en LIDAR_TOPIC
#
# Estructura de terminales que lanza:
#   T1: semantic_octomap (octree semántico)
#   T2: PTv3 segmentation (si no usa el proxy interno)
#   T3: MoveIt2 + bringup SO-101
#   T4: NBV Controller (política PPO)
# =============================================================================

set -e

# ── CALIBRACIÓN — editar antes de cada sesión ─────────────────────────────
PLANT_POS_X=0.50        # metros, frame base del robot
PLANT_POS_Y=0.00
PLANT_POS_Z=0.00

CYLINDER_RADIUS=0.35    # metros — workspace real SO-101 (R=0.32-0.47m)
HEIGHT_MAX=0.21         # metros — altura máxima real SO-101 (lift=15° → z≈0.21m)
N_HEIGHTS=12
MAX_STEPS=25
SCAN_WAIT=3.0           # segundos de espera tras cada movimiento (LiDAR integra)

LIDAR_TOPIC="/nbv/plant_pointcloud"     # topic donde publica el LiDAR físico
# ─────────────────────────────────────────────────────────────────────────────

WORKSPACE_OCTREE="${NBV_OCTREE_WS:-$HOME/workspaces/octree/active-vision}/install/setup.bash"
WORKSPACE_ROS2="${NBV_ARM_WS:-$HOME/ros2_ws}/install/setup.bash"
NBV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POLICY_ONNX="$NBV_ROOT/data/deploy/policy.onnx"

# Verificar que la política fue exportada
if [ ! -f "$POLICY_ONNX" ]; then
    echo "[ERROR] Política no encontrada: $POLICY_ONNX"
    echo "  Ejecutar primero:"
    echo "    conda activate env_isaaclab"
    echo "    python scripts/deploy/export_policy.py"
    exit 1
fi

echo "=============================================="
echo "  NBV Real Robot — Arranque del sistema"
echo "=============================================="
echo "  Planta: ($PLANT_POS_X, $PLANT_POS_Y, $PLANT_POS_Z) m"
echo "  Cilindro: R=${CYLINDER_RADIUS}m, H_max=${HEIGHT_MAX}m"
echo "  Política: $POLICY_ONNX"
echo "=============================================="
echo ""

# ── Detectar emulador de terminal disponible ─────────────────────────────
if command -v gnome-terminal &>/dev/null; then
    TERM_CMD="gnome-terminal --"
elif command -v xterm &>/dev/null; then
    TERM_CMD="xterm -e"
else
    echo "[ERROR] No se encontró gnome-terminal ni xterm."
    echo "  Ejecutar manualmente los comandos de cada terminal."
    echo ""
    _print_manual_instructions
    exit 1
fi

# ── Terminal 1: Semantic OctoMap ─────────────────────────────────────────
echo "[T1] Lanzando semantic_octomap (1 env para robot real)..."
$TERM_CMD bash -c "
    echo '=== T1: Semantic OctoMap ==='
    source /opt/ros/jazzy/setup.bash
    source $WORKSPACE_OCTREE
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py \
        num_envs:=1 \
        rviz:=false
    exec bash
" &
sleep 2

# ── Terminal 2: MoveIt2 + SO-101 bringup ────────────────────────────────
echo "[T2] Lanzando MoveIt2 + SO-101..."
$TERM_CMD bash -c "
    echo '=== T2: MoveIt2 SO-101 ==='
    source /opt/ros/jazzy/setup.bash
    source $WORKSPACE_ROS2
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    ros2 launch so_arm_100_moveit_config demo.launch.py
    exec bash
" &
sleep 5

# ── Terminal 3: NBV Controller ───────────────────────────────────────────
echo "[T3] Lanzando NBV Controller..."
$TERM_CMD bash -c "
    echo '=== T3: NBV Controller ==='
    source /opt/ros/jazzy/setup.bash
    source $WORKSPACE_OCTREE
    source $WORKSPACE_ROS2
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    cd $NBV_ROOT
    python3 scripts/deploy/nbv_controller.py \
        --plant_pos $PLANT_POS_X $PLANT_POS_Y $PLANT_POS_Z \
        --radius $CYLINDER_RADIUS \
        --height_max $HEIGHT_MAX \
        --n_heights $N_HEIGHTS \
        --max_steps $MAX_STEPS \
        --scan_wait $SCAN_WAIT \
        --policy $POLICY_ONNX
    exec bash
" &

echo ""
echo "Sistema iniciado. Terminales abiertas:"
echo "  T1 — semantic_octomap (octree semántico)"
echo "  T2 — MoveIt2 + SO-101"
echo "  T3 — NBV Controller (política PPO)"
echo ""
echo "Para detener todo: Ctrl+C en cada terminal"

_print_manual_instructions() {
    echo "────────────────────────────────────────────────"
    echo "TERMINAL 1 — Semantic OctoMap:"
    echo "  source /opt/ros/jazzy/setup.bash"
    echo "  source $WORKSPACE_OCTREE"
    echo "  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp"
    echo "  ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py num_envs:=1 rviz:=false"
    echo ""
    echo "TERMINAL 2 — MoveIt2 + SO-101:"
    echo "  source /opt/ros/jazzy/setup.bash"
    echo "  source $WORKSPACE_ROS2"
    echo "  ros2 launch so_arm_100_moveit_config demo.launch.py"
    echo ""
    echo "TERMINAL 3 — NBV Controller:"
    echo "  source /opt/ros/jazzy/setup.bash && source $WORKSPACE_OCTREE && source $WORKSPACE_ROS2"
    echo "  cd $NBV_ROOT"
    echo "  python3 scripts/deploy/nbv_controller.py \\"
    echo "    --plant_pos $PLANT_POS_X $PLANT_POS_Y $PLANT_POS_Z \\"
    echo "    --radius $CYLINDER_RADIUS --height_max $HEIGHT_MAX \\"
    echo "    --max_steps $MAX_STEPS --scan_wait $SCAN_WAIT"
    echo "────────────────────────────────────────────────"
}
