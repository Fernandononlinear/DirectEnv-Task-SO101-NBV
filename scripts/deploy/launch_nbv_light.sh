#!/usr/bin/env bash
# =============================================================================
# launch_nbv_light.sh — Prueba LIGERA del deployment (SIN PTv3).
#
#   Levanta: hardware, extrínseca LiDAR, LiDAR, bridge, octree (sin ptv3), controller.
#   NO corre PTv3 → no compite con el entrenamiento por la GPU.
#   Sirve para validar GEOMETRÍA / ALCANCE / APUNTADO viendo el brazo moverse
#   y la nube cruda en RViz. (La obs semántica va en ceros → la política repetirá
#   vistas; eso es esperado en la prueba ligera.)
#
#   Prefiere tmux (mata todo con: tmux kill-session -t nbvlight).
#
# Uso:
#   ./scripts/deploy/launch_nbv_light.sh                 # planta [0,-0.35,0.125]
#   ./scripts/deploy/launch_nbv_light.sh 0 -0.35 0.125
# =============================================================================
set -uo pipefail

PX="${1:-0}"; PY="${2:--0.35}"; PZ="${3:-0.125}"
PLANT_POS="$PX $PY $PZ"
CROP=0.5
MAX_STEPS=12
SCAN_WAIT=3.0
SERIAL_PORT=/dev/ttyACM0
POLICY=data/deploy/policy.onnx
TF_XYZRPY="--x 0.0 --y 0.0 --z 0.011 --roll 1.5708 --pitch 3.14159 --yaw 0"
NBV_ROOT="$HOME/NBV/NBV_PPO"

RMW='export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp'
ROS='source /opt/ros/jazzy/setup.bash'
WA="source $HOME/ros2_ws/install/setup.bash"
WO="source $HOME/workspaces/octree/active-vision/install/setup.bash"

C_HW="$RMW; $ROS; $WA; sudo chmod a+rw $SERIAL_PORT; ros2 launch so_arm_100_bringup hardware.launch.py use_fake_hardware:=false serial_port:=$SERIAL_PORT servo_speed:=300 rviz:=false"
C_TF="sleep 6; $RMW; $ROS; ros2 run tf2_ros static_transform_publisher $TF_XYZRPY --frame-id End_Effector --child-frame-id seyond"
C_LIDAR="$RMW; $ROS; $WA; ros2 launch hd1r_visualization hummingbird.launch.py"
C_BRIDGE="sleep 8; $RMW; $ROS; $WA; cd $NBV_ROOT; python3 scripts/deploy/lidar_bridge.py --plant_pos $PLANT_POS --crop_size $CROP --target_frame base_link"
C_OCTREE="sleep 4; $RMW; $ROS; $WO; ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py num_envs:=1 use_ptv3_node:=false world_frame_id:=base_link resolution:=0.003 rviz:=true"
C_NBV_ENV="$RMW; $ROS; $WO; $WA; cd $NBV_ROOT"
NBV_RUN="python3 scripts/deploy/nbv_controller.py --plant_pos $PLANT_POS --max_steps $MAX_STEPS --scan_wait $SCAN_WAIT --policy $POLICY --home_pose 0 0.6 -0.6 0 0"

echo "Prueba LIGERA (sin PTv3). Planta=($PLANT_POS)  policy=$POLICY"

if command -v tmux >/dev/null 2>&1; then
    S=nbvlight
    tmux kill-session -t $S 2>/dev/null || true
    tmux new-session -d -s $S -n hardware; tmux send-keys -t $S:hardware "$C_HW" C-m
    tmux new-window -t $S -n tf;      tmux send-keys -t $S:tf     "$C_TF" C-m
    tmux new-window -t $S -n lidar;   tmux send-keys -t $S:lidar  "$C_LIDAR" C-m
    tmux new-window -t $S -n bridge;  tmux send-keys -t $S:bridge "$C_BRIDGE" C-m
    tmux new-window -t $S -n octree;  tmux send-keys -t $S:octree "$C_OCTREE" C-m
    tmux new-window -t $S -n nbv;     tmux send-keys -t $S:nbv    "$C_NBV_ENV" C-m
    sleep 1; tmux send-keys -t $S:nbv "$NBV_RUN"   # pre-cargado (sin ejecutar): Enter para correr
    tmux select-window -t $S:octree
    echo ""
    echo "tmux '$S' listo. Ventanas: 0 hardware, 1 tf, 2 lidar, 3 bridge, 4 octree, 5 nbv."
    echo "Navegar: Ctrl-b + [0..5].  Ventana 5 (nbv): comando ya escrito → Enter para lanzar."
    echo "MATAR TODO:  tmux kill-session -t $S"
    tmux attach -t $S
elif command -v gnome-terminal >/dev/null 2>&1; then
    gnome-terminal \
        --tab --title=hardware -- bash -c "$C_HW; exec bash" \
        --tab --title=tf       -- bash -c "$C_TF; exec bash" \
        --tab --title=lidar    -- bash -c "$C_LIDAR; exec bash" \
        --tab --title=bridge   -- bash -c "$C_BRIDGE; exec bash" \
        --tab --title=octree   -- bash -c "$C_OCTREE; exec bash" \
        --tab --title=nbv      -- bash -c "$C_NBV_ENV; echo; echo '>>> corre:'; echo '$NBV_RUN'; exec bash"
    echo "gnome-terminal con 6 pestañas. En 'nbv' está el comando listo. (Para tmux: sudo apt install tmux)"
else
    echo "[ERROR] No hay tmux ni gnome-terminal."; exit 1
fi
