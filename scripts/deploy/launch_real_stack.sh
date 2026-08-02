#!/usr/bin/env bash
# =============================================================================
# launch_real_stack.sh — Experimento NBV COMPLETO en el robot REAL.
#
# Es el "gemelo real" de ~/so101-movimiento/launch_sim_stack.sh: MISMO pipeline
# de percepción + MISMO nbv_controller.py con los MISMOS parámetros del digital
# twin. Lo único que cambia respecto al twin es el BACKEND de hardware:
#
#     TWIN (Isaac Sim)                    REAL (este script)
#     ─────────────────────────          ───────────────────────────────
#     rsp_only.launch.py (TF)            hardware.launch.py (servos + TF +
#     so100_fjt_bridge.py  ────────►       ros2_control 'arm_controller')
#     RTX LiDAR en Isaac    ────────►     driver Seyond D1-R (/iv_points)
#     TF URDF base→seyond   ────────►     static_transform_publisher (extrínseca
#                                          CALIBRADA del twin, ver §T2)
#     lidar_bridge/PTv3/octree/getrle/nbv_controller  ==  IDÉNTICOS
#
# El action server /arm_controller/follow_joint_trajectory que en el twin falsea
# so100_fjt_bridge.py lo provee en real ros2_control (joint_trajectory_controller
# spawneado por hardware.launch.py). MoveIt (embebido en nbv_controller vía
# MoveItPy) le manda la trayectoria igual en ambos casos → el controlador NBV
# no distingue sim de real.
#
# Uso:
#   ./scripts/deploy/launch_real_stack.sh                 # planta = PLANT_POS de abajo
#   ./scripts/deploy/launch_real_stack.sh 0 -0.35 0       # override plant_pos
#
# Prerrequisitos (una vez): ver BRINGUP_REAL_TWIN.md.
# =============================================================================
set -uo pipefail

# ── CALIBRACIÓN — EDITAR antes de cada sesión ────────────────────────────────
# Posición de la planta en frame base_link del robot [m]. MEDIR físicamente.
# Debe ir en el lado que mira el arco de viewpoints (arc_center=π/2 = +Y): la
# planta enfrente del brazo, su cara "de escaneo" hacia el brazo (como el twin).
PX="${1:-0.0}"; PY="${2:--0.35}"; PZ="${3:-0.0}"
PLANT_POS="$PX $PY $PZ"

SERIAL_PORT="/dev/ttyACM0"     # puerto del board de servos (o /dev/ttyUSB0)
SERVO_SPEED=300                # ticks/s — lento y seguro para el experimento
LIDAR_IP="172.168.1.10"        # IP del Hummingbird D1-R

# Parámetros del cilindro/política = LOS DEL DIGITAL TWIN (launch_sim_stack.sh).
RADIUS=0.50
ARC=0.6981317                  # 40° — arco frontal estrecho (twin)
ARC_CENTER=1.5707963           # π/2 = +Y (arco mira al brazo)
# Wrist_Roll que deja el LiDAR HORIZONTAL. En el twin es 1.591, pero en ESTE brazo
# real el cero del servo está desfasado ~90° → CALIBRADO a 0.0 (verificado con
# move_to: 1.2 0.4 -0.4 0 0.0 = horizontal). Se usa en el grid, home y prehome.
WRIST_ROLL=0.0
ZMIN=0.02
HEIGHT_MAX=0.25
PLANT_COLL_R=0.10              # cilindro de colisión de la planta en MoveIt
PLANT_COLL_H=0.42
HOME_POSE="1.2 0.4 -0.4 0 $WRIST_ROLL"   # el 5º valor = WRIST_ROLL (horizontal)
MAX_STEPS=12                   # dry-run del twin. Sube a 25 para el experimento.
SCAN_WAIT=3.0
CROP=0.5                       # (solo si NO_CROP=0) crop generoso ~1m.
# NO_CROP=1 restaurado (2026-07-21): nube COMPLETA para que PTv3 segmente con
# contexto. El octree queda grande (~1GB) y los PLY por vista pueden salir
# incompletos, PERO la visualización sale del ROSBAG (--record_bag, graba los
# semantic_markers en vivo) → el replay en RViz se ve bien. Para PLY limpios usar 0.
NO_CROP=1

# El driver estampa la nube en 'lidar_optical'. Ese frame lo publica una TF estática
# TUNABLE (scripts/deploy/lidar_extrinsic.py) End_Effector→lidar_optical, para poder
# CALIBRAR la extrínseca en vivo (ajusta EXT_RPY/EXT_XYZ y reinicia solo la ventana
# 'extrinsic'). Objetivo: suelo plano en z=0 y planta sobre el marcador (adelante).
LIDAR_FRAME="lidar_optical"
EXT_RPY="-1.74 0 -1.47"          # roll pitch yaw [rad] — CALIBRADO 2026-07-21 (suelo plano + planta sobre marcador)
EXT_XYZ="0.01 0.1 0.1"           # x y z [m]
# ─────────────────────────────────────────────────────────────────────────────

NBV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYCEPT="${NBV_POINTCEPT_ENV:-$HOME/anaconda3/envs/pointcept}/bin/python3"
POLICY="data/deploy/policy.onnx"

if [ ! -f "$NBV_ROOT/$POLICY" ]; then
    echo "[ERROR] Política no encontrada: $NBV_ROOT/$POLICY"
    echo "        conda activate env_isaaclab && python scripts/deploy/export_policy.py"
    exit 1
fi

# Entorno común. Robot REAL = todo system-ROS2 (sin Isaac) → cyclonedds normal,
# SIN el CYCLONEDDS_URI de interop con Isaac (ese era solo para el twin).
DDS="export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export ROS_DOMAIN_ID=0"
ROS='source /opt/ros/jazzy/setup.bash'
WA="source ${NBV_ARM_WS:-$HOME/ros2_ws}/install/setup.bash"
WO="source ${NBV_OCTREE_WS:-$HOME/workspaces/octree/active-vision}/install/setup.bash"
RVIZ_ENV="export DISPLAY=${DISPLAY:-:0}; unset SESSION_MANAGER; export QT_QPA_PLATFORM=xcb"

# ── Comandos por ventana ─────────────────────────────────────────────────────
# 0) Brazo real con URDF DEL TWIN: ros2_control (servos, arm_controller,
#    /joint_states) con URDF real + robot_state_publisher con URDF del twin →
#    TF base_link…End_Effector…centro_optico…lidar_frame + modelo con LiDAR (sin
#    pinza) en RViz. Los frames del LiDAR salen del URDF, no de un static TF.
C_ARM="$DDS; $ROS; $WA; sudo chmod a+rw $SERIAL_PORT 2>/dev/null; \
ros2 launch $NBV_ROOT/scripts/deploy/hardware_lidar.launch.py \
serial_port:=$SERIAL_PORT servo_speed:=$SERVO_SPEED"

# 0b) Extrínseca TUNABLE End_Effector → lidar_optical (frame de la nube).
C_EXT="sleep 4; $DDS; $ROS; cd $NBV_ROOT; \
python3 scripts/deploy/lidar_extrinsic.py $EXT_RPY $EXT_XYZ End_Effector $LIDAR_FRAME"

# 1) Driver del LiDAR físico Seyond D1-R → /iv_points estampado en 'lidar_optical'.
C_LIDAR="sleep 6; $DDS; $ROS; $WA; \
ros2 launch hd1r_visualization hummingbird.launch.py lidar_ip:=$LIDAR_IP \
frame_id:=$LIDAR_FRAME rviz:=false"

# 3) Bridge /iv_points → /nbv/plant_pointcloud (transform a base_link [+ crop]).
if [ "${NO_CROP:-0}" = "1" ]; then BRIDGE_FILTER="--no_crop"; else BRIDGE_FILTER="--crop_size $CROP"; fi
C_BRIDGE="sleep 8; $DDS; $ROS; $WA; cd $NBV_ROOT; \
python3 scripts/deploy/lidar_bridge.py --in_topic /iv_points \
--out_topic /nbv/plant_pointcloud --target_frame base_link \
--plant_pos $PLANT_POS $BRIDGE_FILTER"

# 4) PTv3 segmentación semántica (salida remapeada a _0, python de conda pointcept).
C_PTV3="sleep 10; $DDS; $ROS; $WO; \
ros2 run ptv3_segmentation_ros2 ptv3_node --ros-args \
-r /nbv/semantic_pointcloud:=/nbv/semantic_pointcloud_0 \
-p conda_python:=$PYCEPT"

# 5) Octree semántico (3mm, base_link) → servicio GetRLE.
C_OCTREE="sleep 12; $DDS; $ROS; $WO; \
ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py \
num_envs:=1 use_ptv3_node:=false world_frame_id:=base_link resolution:=0.003 rviz:=false"

# 6) Marcador de la planta en RViz (/plant_marker, base_link) = DÓNDE colocar la
#    planta física. Usa el STL real; si no existe, cae a un cilindro.
PLANT_MESH="${NBV_PLANT_MESH:-$HOME/planta_imprimible.stl}"
if [ -f "$PLANT_MESH" ]; then
    MARKER_ARGS="--mesh file://$PLANT_MESH --mesh_scale 0.001"
else
    MARKER_ARGS="--height $PLANT_COLL_H --radius $PLANT_COLL_R"
fi
C_MARKER="sleep 13; $DDS; $ROS; cd $NBV_ROOT; \
python3 scripts/deploy/plant_marker.py --plant_pos $PLANT_POS $MARKER_ARGS"

# 7) RViz del experimento (opcional).
C_RVIZ="sleep 14; $DDS; $ROS; $WA; $RVIZ_ENV; \
rviz2 -d scripts/deploy/nbv_experiment.rviz 2>/dev/null || rviz2"

# 7) NBV Controller: MISMO comando/params que el twin (launch_sim_stack.sh).
C_NBV_ENV="$DDS; $ROS; $WO; $WA; cd $NBV_ROOT"
NBV_RUN="python3 scripts/deploy/nbv_controller.py --plant_pos $PLANT_POS \
--radius $RADIUS --arc $ARC --arc_center $ARC_CENTER --wrist_roll $WRIST_ROLL \
--zmin $ZMIN --height_max $HEIGHT_MAX \
--plant_collision_radius $PLANT_COLL_R --plant_collision_height $PLANT_COLL_H \
--home_pose $HOME_POSE --policy $POLICY --max_steps $MAX_STEPS --scan_wait $SCAN_WAIT \
--prehome --prehome_time 6 --mask_visited --reset_octree --record_bag"

echo "=================================================================="
echo " NBV REAL — gemelo de launch_sim_stack.sh (backend = HARDWARE)"
echo "   Planta (base_link): ($PLANT_POS) m   |  R=$RADIUS arc=${ARC}rad"
echo "   Serial=$SERIAL_PORT  LiDAR=$LIDAR_IP  max_steps=$MAX_STEPS"
echo "=================================================================="

if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] tmux no disponible."; exit 1
fi

S=realstack
tmux kill-session -t $S 2>/dev/null || true
tmux new-session -d -s $S -n arm;     tmux send-keys -t $S:arm    "$C_ARM"    C-m
tmux new-window  -t $S -n extrinsic;  tmux send-keys -t $S:extrinsic "$C_EXT" C-m
tmux new-window  -t $S -n lidar;      tmux send-keys -t $S:lidar  "$C_LIDAR"  C-m
tmux new-window  -t $S -n bridge;     tmux send-keys -t $S:bridge "$C_BRIDGE" C-m
tmux new-window  -t $S -n ptv3;       tmux send-keys -t $S:ptv3   "$C_PTV3"   C-m
tmux new-window  -t $S -n octree;     tmux send-keys -t $S:octree "$C_OCTREE" C-m
tmux new-window  -t $S -n marker;     tmux send-keys -t $S:marker "$C_MARKER" C-m
tmux new-window  -t $S -n rviz;       tmux send-keys -t $S:rviz   "$C_RVIZ"   C-m
tmux new-window  -t $S -n nbv;        tmux send-keys -t $S:nbv    "$C_NBV_ENV" C-m
sleep 1
# Comando NBV PRE-CARGADO SIN Enter: mueve el brazo REAL → revisa y pulsa Enter tú.
tmux send-keys -t $S:nbv "$NBV_RUN"
tmux select-window -t $S:nbv

cat <<EOF

tmux '$S' listo: 0 arm  1 extrinsic  2 lidar  3 bridge  4 ptv3  5 octree  6 marker  7 rviz  8 nbv

ORDEN DE VERIFICACIÓN (antes de pulsar Enter en la ventana 8 'nbv'):
  [1] ventana 0 'arm'      → 'arm_controller' spawneado, /joint_states publica.
  [2] ventana 1 'extrinsic'→ TF End_Effector→lidar_optical publicada.
  [3] ventana 2 'lidar'    → ros2 topic hz /iv_points ≈ 10 Hz.
  [4] ventana 3 'bridge'   → '[bridge] cloud #N: … pts en base_link' (>0).
  [5] ventana 6 'marker'   → /plant_marker: DÓNDE colocar la planta física.
  [6] RViz (fixed frame base_link): CALIBRA la extrínseca → el SUELO de la nube debe
      quedar plano en z=0 y la planta caer sobre el marcador (adelante, no atrás).
      Ajusta EXT_RPY/EXT_XYZ arriba (o reinicia la ventana 'extrinsic' con:
      python3 scripts/deploy/lidar_extrinsic.py ROLL PITCH YAW  0 0.0577 0.00011 End_Effector lidar_optical).
  [7] ventana 4 'ptv3'     → loguea clases segmentadas.
  [8] ventana 5 'octree'   → 'insertCloudCallback cloud #…'.
  [9] ventana 8 'nbv'      → SOLO cuando la extrínseca esté OK, pulsa Enter.
      Espera '[GetRLE] Proxy listo' y que las vistas sean VARIADAS.

  ⚠ El brazo se MOVERÁ. Lo PRIMERO que hace 'nbv' es un DESPLIEGUE a home
    (--prehome, directo sin MoveIt) por si arranca plegado fuera de límites URDF
    — es un giro grande de muñeca. Ten a mano el paro y vigila el soporte del LiDAR.
    Dry-run sin mover: quita --prehome y añade --sim al comando de la ventana 8.
    Experimento completo: sube MAX_STEPS a 25 arriba.

  MATAR TODO: tmux kill-session -t $S
EOF
tmux attach -t $S
