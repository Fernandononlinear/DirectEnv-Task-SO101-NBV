# Bring-up NBV REAL — el digital twin en movimiento con LiDAR y brazo reales

Este runbook **une las dos partes**: el pipeline del digital twin
(`~/so101-movimiento/launch_sim_stack.sh`, Isaac Sim) y el deployment real
(LiDAR D1-R + SO-100). El resultado es un solo experimento real que corre con
**exactamente los parámetros del twin**.

Lanzador todo-en-uno: **`scripts/deploy/launch_real_stack.sh`** (tmux, 8 ventanas).
Este documento explica qué cambia respecto al twin y los 2 pasos que exigen
calibrar con el hardware delante. Supersede a `BRINGUP_REAL_DDQNv3.md` (que traía
la extrínseca y el radio viejos, pre-twin).

---

## Qué es idéntico al twin y qué cambia

| Etapa | Digital twin (Isaac) | Real (este runbook) |
|---|---|---|
| Estado del brazo + TF + **URDF/visual** | Isaac + `so_arm_100_lidar.urdf` (LiDAR, sin pinza) | `hardware_lidar.launch.py`: ros2_control (URDF real, servos) + `robot_state_publisher` con **el MISMO `so_arm_100_lidar.urdf`** |
| Ejecutor de trayectorias | `so100_fjt_bridge.py` → `/joint_command` de Isaac | ros2_control `arm_controller` (real) |
| Sensor | RTX LiDAR en Isaac → `/nbv/lidar_raw` (frame `lidar_frame`, X-forward) | driver Seyond → `/iv_points` (frame `centro_optico`, Z-forward) |
| Extrínseca + frames LiDAR | dentro del URDF `so_arm_100_lidar.urdf` | **mismo URDF** vía `robot_state_publisher` (no static TF) |
| `lidar_bridge` → `/nbv/plant_pointcloud` | **idéntico** (`--in_topic /nbv/lidar_raw`) | **idéntico** (`--in_topic /iv_points`) |
| PTv3 → octree(3mm) → GetRLE | **idéntico** | **idéntico** |
| `nbv_controller.py` (DDQN→MoveIt) | **idéntico, mismos args** | **idéntico, mismos args** |

Clave: el action server `/arm_controller/follow_joint_trajectory` que en el twin
**falsea** `so100_fjt_bridge.py`, en real lo provee ros2_control. MoveIt (embebido
en `nbv_controller` vía MoveItPy, `moveit_manage_controllers=False`) le manda la
trayectoria igual en ambos → el controlador NBV **no distingue sim de real**. Por
eso NO hay que lanzar un `move_group`/`demo.launch.py` aparte (a diferencia del
viejo `launch_real_robot.sh`, que era incorrecto).

## Parámetros del twin adoptados (de `launch_sim_stack.sh`)

```
--radius 0.50  --arc 0.6981317 (40°)  --arc_center 1.5707963 (π/2, +Y)
--wrist_roll 1.591  --zmin 0.02  --height_max 0.25
--plant_collision_radius 0.10  --plant_collision_height 0.42
--home_pose 1.2 0.4 -0.4 0 1.591   --scan_wait 3
```
El radio 0.50 > alcance (~0.45 m) NO es problema: `build_so100_joint_grid` +
`nearest_so100_config` mapean cada viewpoint al config de juntas alcanzable más
cercano; el cilindro es "virtual" para la política.

---

## Prerrequisitos (una vez)
- Brazo calibrado (5 juntas home≈0, gripper bypasseado).
- Política exportada: `data/deploy/policy.onnx` (+`scaler.npz`).
- LiDAR montado en el efector con el soporte impreso, energizado (12V) y en red
  (`ping 172.168.1.10`).
- `env pointcept` + workspaces `~/ros2_ws/install` y
  `~/workspaces/octree/active-vision/install` compilados.

## Arranque
```bash
cd ~/NBV/NBV_PPO
# editar arriba de launch_real_stack.sh: PLANT_POS, SERIAL_PORT, LIDAR_IP
./scripts/deploy/launch_real_stack.sh 0 -0.35 0     # x y z de la planta en base_link
```
El script abre tmux `realstack` con: `0 arm · 1 extrinsic · 2 lidar · 3 bridge ·
4 ptv3 · 5 octree · 6 rviz · 7 nbv`. El comando del NBV queda **pre-escrito sin
Enter** en la ventana 7 → verifica todo y recién ahí pulsa Enter.

---

## Modelo/frames del LiDAR = los del twin (URDF compartido)

El `robot_state_publisher` del bringup real usa **el mismo URDF que Isaac Sim**
(`~/so101-movimiento/so100_lidar_description/urdf/so_arm_100_lidar.urdf`),
alimentado por los `/joint_states` reales. Por eso:
- RViz muestra el modelo con el **LiDAR** (sin pinza), igual que el twin.
- Los frames `centro_optico` y `lidar_frame` cuelgan de `End_Effector` desde el
  URDF → **no** hace falta un `static_transform_publisher`.
- El driver Seyond estampa la nube en `centro_optico` (Z-forward), que COINCIDE
  con la convención del D1-R real (datasheet: +Z=adelante, +X=arriba, +Y=derecha)
  → `lidar_bridge` la transforma a `base_link` con la TF del URDF. NO usar
  `lidar_frame` (X-forward, era para el RTX del twin → rota la nube 90°).

ros2_control usa aparte el URDF **real** (con etiquetas ros2_control) solo para
mover los servos; no publica TF, así que no hay conflicto. Los joints de ambos
URDF son idénticos (`Shoulder_Rotation…Wrist_Roll`), así que los `/joint_states`
alimentan el twin sin remapeos.

## Los 2 pasos que SÍ exigen el hardware delante

### Verificar la extrínseca en RViz (fixed frame = base_link)
Con el bridge corriendo, la nube `/nbv/plant_pointcloud` debe caer **sobre la
planta física**. Si sale rotada/desplazada, la extrínseca vive en el URDF del
twin (`centro_optico_joint` de `so_arm_100_lidar.urdf`, `xyz=0 0.0577 0.00011
rpy=π/2 π/2 0`) → afínala ahí (el FOV de 140° tolera ±1–2 cm) y RViz + el bridge
lo toman al reiniciar la ventana `arm`.

### Medir la planta → `--plant_pos`
`PLANT_POS` (arg 1-3 del launcher) es el centro de la planta en `base_link` [m].
Colócala como en el twin: enfrente del brazo, con su cara de escaneo hacia el
brazo (coherente con `arc_center=π/2`). Si la mueves de sitio, actualiza los 3
valores — se usan igual en el bridge (crop) y en el controller (grid + colisión).

---

## Checklist de verificación (ventana por ventana)
- [ ] `arm`: `arm_controller` spawneado; `/joint_states` OK; RViz muestra el
      modelo con LiDAR (sin pinza) y frames `centro_optico`/`lidar_frame`.
- [ ] `lidar`: `ros2 topic hz /iv_points` ≈ 10 Hz (frame `centro_optico`).
- [ ] `bridge`: log `[bridge] cloud #N: … pts en base_link` (>0).
- [ ] RViz (fixed frame `base_link`): nube **sobre** la planta.
- [ ] `ptv3`: loguea clases segmentadas.
- [ ] `octree`: `insertCloudCallback cloud #…`.
- [ ] `nbv`: `[GetRLE] Proxy listo`, obs ≠ 0, vistas **variadas**, brazo se mueve.

## Experimento
Tras dry-run OK (`--sim` en la ventana 7 no mueve el brazo): subir `MAX_STEPS` a
25 en el launcher, guardar la nube acumulada y correr `scripts/evaluate_coverage.py`
vs GT. Comparar DDQNv3 / Random / Fixed-sweep (5 reps c/u).

## Caveats heredados del twin
- **PTv3 sim2real**: entrenado en maíz real; sobre planta impresa/D1-R sin color
  la segmentación puede degradarse (todo → Soil). El loop corre igual pero la obs
  semántica puede ser pobre. Fallback: variante xyz-only del modelo (ver
  `BRINGUP_REAL_DDQNv3.md` §T5). Es problema de calidad, no de funcionamiento.
- Con obs semántica degenerada la política puede quedarse pegada en una vista; el
  parche `--mask_visited` fuerza vistas nuevas (off por defecto, como el twin).
