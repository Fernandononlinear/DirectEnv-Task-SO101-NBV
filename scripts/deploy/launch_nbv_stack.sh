#!/usr/bin/env bash
# =============================================================================
# launch_nbv_stack.sh — Arranca TODO el stack NBV real en una sola ventana.
#
#   Prefiere tmux (1 sesión, N ventanas, se mata todo con: tmux kill-session -t nbv)
#   Si no hay tmux, usa gnome-terminal (1 ventana con pestañas).
#
# Uso:
#   ./scripts/deploy/launch_nbv_stack.sh                 # usa PLANT_POS por defecto
#   ./scripts/deploy/launch_nbv_stack.sh 0.30 0.0 0.15   # planta en base_link [m]
#
# Componentes (en orden): hardware, tf extrínseca, lidar, bridge, ptv3, octree.
# El NBV controller (que MUEVE el brazo) queda PRE-CARGADO pero NO se ejecuta:
# lo lanzas tú con Enter cuando la percepción esté OK y la planta colocada.
# =============================================================================
set -uo pipefail

# ── Parámetros (editar o pasar por CLI) ──────────────────────────────────────
PX="${1:-0}"; PY="${2:--0.35}"; PZ="${3:-0.125}"
PLANT_POS="$PX $PY $PZ"
CROP=0.5
RADIUS=0.35
HEIGHT_MAX=0.25   # deployment-native (nbv_cylinder_height); zmin/arc quedan en defaults del controller (0.02 / π)
MAX_STEPS=5
SCAN_WAIT=3.0
SERIAL_PORT=/dev/ttyACM0
POLICY=data/deploy/policy.onnx
TF_XYZRPY="--x 0.0 --y 0.0 --z 0.011 --roll 1.5708 --pitch 3.14159 --yaw 0"
NBV_ROOT="$HOME/NBV/NBV_PPO"
PYCEPT="$HOME/anaconda3/envs/pointcept/bin/python3"

# ── Prefijos de entorno ──────────────────────────────────────────────────────
RMW='export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp'
ROS='source /opt/ros/jazzy/setup.bash'
WA="source $HOME/ros2_ws/install/setup.bash"
WO="source $HOME/workspaces/octree/active-vision/install/setup.bash"

# ── Comando de cada componente ───────────────────────────────────────────────
C_HW="$RMW; $ROS; $WA; sudo chmod a+rw $SERIAL_PORT; ros2 launch so_arm_100_bringup hardware.launch.py use_fake_hardware:=false serial_port:=$SERIAL_PORT servo_speed:=300 rviz:=false"
C_TF="sleep 6; $RMW; $ROS; ros2 run tf2_ros static_transform_publisher $TF_XYZRPY --frame-id End_Effector --child-frame-id seyond"
C_LIDAR="$RMW; $ROS; $WA; ros2 launch hd1r_visualization hummingbird.launch.py"
C_BRIDGE="sleep 8; $RMW; $ROS; $WA; cd $NBV_ROOT; python3 scripts/deploy/lidar_bridge.py --plant_pos $PLANT_POS --crop_size $CROP --target_frame base_link"
C_PTV3="sleep 4; $RMW; $ROS; $WO; ros2 run ptv3_segmentation_ros2 ptv3_node --ros-args -r /nbv/semantic_pointcloud:=/nbv/semantic_pointcloud_0 -p conda_python:=$PYCEPT"
C_OCTREE="sleep 4; $RMW; $ROS; $WO; ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py num_envs:=1 use_ptv3_node:=false world_frame_id:=base_link resolution:=0.003 rviz:=false"
C_NBV_ENV="$RMW; $ROS; $WO; $WA; cd $NBV_ROOT"
C_RVIZ="sleep 6; $RMW; $ROS; $WA; cd $NBV_ROOT; python3 scripts/deploy/plant_marker.py --plant_pos $PLANT_POS --height 0.20 --radius 0.06 > /tmp/plant_marker.log 2>&1 & rviz2 -d scripts/deploy/nbv_experiment.rviz"
NBV_RUN="python3 scripts/deploy/nbv_controller.py --plant_pos $PLANT_POS --radius $RADIUS --height_max $HEIGHT_MAX --max_steps $MAX_STEPS --scan_wait $SCAN_WAIT --policy $POLICY"

echo "Planta=($PLANT_POS)  radius=$RADIUS  h_max=$HEIGHT_MAX  policy=$POLICY"

if command -v tmux >/dev/null 2>&1; then
    S=nbv
    tmux kill-session -t $S 2>/dev/null || true
    tmux new-session  -d -s $S -n hardware
    tmux send-keys -t $S:hardware "$C_HW" C-m
    tmux new-window -t $S -n tf;      tmux send-keys -t $S:tf     "$C_TF" C-m
    tmux new-window -t $S -n lidar;   tmux send-keys -t $S:lidar  "$C_LIDAR" C-m
    tmux new-window -t $S -n bridge;  tmux send-keys -t $S:bridge "$C_BRIDGE" C-m
    tmux new-window -t $S -n ptv3;    tmux send-keys -t $S:ptv3   "$C_PTV3" C-m
    tmux new-window -t $S -n octree;  tmux send-keys -t $S:octree "$C_OCTREE" C-m
    tmux new-window -t $S -n rviz;    tmux send-keys -t $S:rviz   "$C_RVIZ" C-m
    tmux new-window -t $S -n nbv;     tmux send-keys -t $S:nbv    "$C_NBV_ENV" C-m
    # comando del controller PRE-CARGADO (sin ejecutar): presiona Enter para correr
    sleep 1; tmux send-keys -t $S:nbv "$NBV_RUN"
    tmux select-window -t $S:rviz
    echo ""
    echo "Sesión tmux '$S' lista. Navegación: Ctrl-b + [0..7] o Ctrl-b n/p."
    echo "Ventana 'nbv' (7): comando ya escrito → Enter para lanzar el experimento."
    echo "MATAR TODO:  tmux kill-session -t $S"
    tmux attach -t $S
elif command -v gnome-terminal >/dev/null 2>&1; then
    gnome-terminal \
        --tab --title=hardware -- bash -c "$C_HW; exec bash" \
        --tab --title=tf       -- bash -c "$C_TF; exec bash" \
        --tab --title=lidar    -- bash -c "$C_LIDAR; exec bash" \
        --tab --title=bridge   -- bash -c "$C_BRIDGE; exec bash" \
        --tab --title=ptv3     -- bash -c "$C_PTV3; exec bash" \
        --tab --title=octree   -- bash -c "$C_OCTREE; exec bash" \
        --tab --title=nbv      -- bash -c "$C_NBV_ENV; echo; echo '>>> Cuando percepción OK, corre:'; echo '$NBV_RUN'; exec bash"
    echo "Ventana gnome-terminal con 7 pestañas lanzada. En la pestaña 'nbv' está el comando del experimento listo para copiar/pegar."
    echo "(Para una mejor experiencia de 1-comando-mata-todo: sudo apt install tmux)"
else
    echo "[ERROR] No hay tmux ni gnome-terminal. Instala uno: sudo apt install tmux"
    exit 1
fi
