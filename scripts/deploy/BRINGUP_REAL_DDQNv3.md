# Bring-up NBV real — DDQNv3 + LiDAR D1-R + planta impresa

Runbook para el experimento NBV completo en el SO-100 real. Cada terminal:
```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source /opt/ros/jazzy/setup.bash
```
Frame de trabajo: **world = base_link**. `--plant_pos` es el mismo (base_link) en el bridge y en el controller.

---

## Prerrequisitos (una vez)
- Brazo calibrado (5 juntas home≈0, gripper bypasseado). `sudo chmod a+rw /dev/ttyACM0`.
- Política exportada: `data/deploy/policy.onnx` (DDQNv3_octreefix, ya hecho).
- LiDAR montado en el efector con el soporte impreso.

## T1 — Hardware del brazo
```bash
source ~/ros2_ws/install/setup.bash
ros2 launch so_arm_100_bringup hardware.launch.py \
    use_fake_hardware:=false serial_port:=/dev/ttyACM0 servo_speed:=300 rviz:=false
```
Publica `/joint_states` + TF `base_link…End_Effector`.

## T2 — Extrínseca LiDAR (End_Effector → seyond)
Derivada del URDF Onshape V2 (centro_optico rígido a la muñeca; el centro óptico
del D1-R coincide ~1cm con End_Effector). Rotación segura (+Z óptico apunta a la
planta = -Y del End_Effector → roll=+90°); traslación ~1cm a afinar en RViz:
```bash
ros2 run tf2_ros static_transform_publisher \
  --x 0.0 --y 0.0 --z 0.011 --roll 1.5708 --pitch 3.14159 --yaw 0 \
  --frame-id End_Effector --child-frame-id seyond
```
Verifica en RViz que `seyond` cuelga de `End_Effector` y que, tras el bridge (T4),
la nube cae SOBRE la planta. Afinar x/y/z ±1-2cm si hace falta (FOV ancho tolera error).

## T3 — Driver del LiDAR
```bash
source ~/ros2_ws/install/setup.bash
ros2 launch hd1r_visualization hummingbird.launch.py     # lidar_ip:=172.168.1.10
ros2 topic hz /iv_points     # (en otra terminal) verificar ~10 Hz
```

## T4 — Bridge /iv_points → /nbv/plant_pointcloud  (NUEVO)
```bash
source ~/ros2_ws/install/setup.bash
cd ~/NBV/NBV_PPO
python3 scripts/deploy/lidar_bridge.py \
    --plant_pos 0.30 0.0 0.15 --crop_size 0.5 --target_frame base_link
# verificar: ros2 topic echo /nbv/plant_pointcloud --once  (frame base_link, con rgb)
```

## T5 — PTv3 segmentación (con remap de salida → _0)
```bash
source ~/workspaces/octree/active-vision/install/setup.bash
ros2 run ptv3_segmentation_ros2 ptv3_node --ros-args \
    -r /nbv/semantic_pointcloud:=/nbv/semantic_pointcloud_0 \
    -p conda_python:=/home/fondecyt/anaconda3/envs/pointcept/bin/python3
```
Modelo: `~/Documents/pointtransform/Pointcept/exp/crops3d_maize/semseg-pt-v3/model/model_best.pth`.
**Fallback si la segmentación sale mala** (D1-R sin color): editar `ptv3_inference.py` para cargar la variante **xyz-only** `semseg-pt-v3-xyz/model/model_best.pth`.

## T6 — Octree semántico (sin ptv3 interno; frame base_link)
```bash
source ~/workspaces/octree/active-vision/install/setup.bash
ros2 launch semantic_octomap_ros2 semantic_mapping.launch.py \
    num_envs:=1 use_ptv3_node:=false \
    world_frame_id:=base_link resolution:=0.003 rviz:=true
# resolution:=0.003 (3mm) para coincidir con el entrenamiento deployment-native
# (deploy-scale 0.063: 0.05×0.063≈3mm, scale-consistente con la sim + footprint del D1-R)
# verificar log: insertCloudCallback cloud #… (… pts)
```
`semantic_octomap_node_0` subscribe `/nbv/semantic_pointcloud_0` (lo que publica T5).

## T7 — NBV Controller (DDQNv3 → MoveIt → brazo)
```bash
source ~/workspaces/octree/active-vision/install/setup.bash
source ~/ros2_ws/install/setup.bash
cd ~/NBV/NBV_PPO
python3 scripts/deploy/nbv_controller.py \
    --plant_pos 0.30 0.0 0.15 --radius 0.35 --height_max 0.21 \
    --max_steps 5 --scan_wait 3.0 --policy data/deploy/policy.onnx
```
Verificar: `[GetRLE] Proxy listo` (no timeout), obs semántica ≠ 0, vistas **variadas**, el brazo se mueve.

---

## Orden de arranque
T1 → T2 → T3 → T4 → T5 → T6 → (verificar octree recibe nubes) → T7.

## Checklist de verificación
- [ ] `ros2 topic hz /iv_points` ~10 Hz
- [ ] TF `base_link → seyond` en RViz
- [ ] `/nbv/plant_pointcloud` con puntos en base_link (T4)
- [ ] PTv3 loguea clases segmentadas (T5)
- [ ] octree `insertCloudCallback` (T6)
- [ ] `getrle_proxy` "Proxy listo" + obs ≠ 0 (T7)
- [ ] brazo ejecuta vistas variadas

## Experimento (tras dry-run OK)
`--max_steps 25`, guardar nube acumulada, y correr `scripts/evaluate_coverage.py` (pendiente) vs GT. Comparar DDQNv3 / Random / Fixed-sweep (5 reps c/u).
