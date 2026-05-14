# Guía Rápida: NBV-PPO + ROS2 + RViz + nvblox

## 1. Reconstrucción del Paquete

```bash
cd /home/fondecyt/NBV/NBV_PPO
# (Usar el método de reconstrucción de tu entorno)
# Ejemplo con colcon:
source /opt/ros/jazzy/setup.bash
colcon build --packages-select NBV_PPO
```

---

## 2. Ejecución con ROS2 Launch

### Opción A: Solo simulación (sin ROS2)
```bash
cd /home/fondecyt/IsaacLab
./isaaclab.sh -p /home/fondecyt/NBV/NBV_PPO/scripts/skrl/train.py \
    --task NBV-PPO-Direct \
    --num_envs 1 \
    --headless
```

### Opción B: Con ROS2 + RViz + nvblox
```bash
# En terminal 1: Launch file (ROS2)
cd /workspaces/isaac_ros-dev
source install/setup.bash
ros2 launch nbv_ros2_bridge nbv_full_stack.launch.py

# Isaac Lab publicará automaticamente en topics ROS2
```

---

## 3. Visualización en RViz2

### Configuración Inicial
1. **Fixed Frame**: `world` (recomendado)
2. **Añadir Displays**:

#### A. PointCloud2 (Nube de puntos lidar)
- **Topic**: `/nbv/plant_pointcloud`
- **Frame**: `world`
- **Color Transformer**: `Intensity` o `RGB8`
- **Size (m)**: 0.02

#### B. MarkerArray (Posiciones del lidar)
- **Topic**: `/nbv/cylinder_positions`
- **Frame**: `world`
- Verás:
  - **100 esferas naranjas** (todas las posiciones posibles)
  - **1 esfera verde** (posición actual del lidar)

#### C. TF (Transformaciones)
- Ver árbol: `world → base_link → lidar_frame`
- Ver también: `world → plant_frame`

#### D. Nvblox Mesh (Reconstrucción 3D)
- **Plugin**: `nvblox_rviz_plugin/NvbloxMesh`
- **Topic**: `/nvblox_node/mesh`
- **Frame**: `plant_frame` (o `world`)

#### E. Nvblox ESDF (Mapa de distancias)
- **Plugin**: `nvblox_rviz_plugin/NvbloxVoxelBlockLayer`
- **Topic**: `/nvblox_node/esdf_slice` o `/nvblox_node/occupancy`
- **Frame**: `plant_frame`

---

## 4. Verificación de Datos ROS2

### Ver topics activos
```bash
ros2 topic list | grep nbv
# Salida esperada:
# /nbv/plant_pointcloud
# /nbv/plant_pointcloud_fixed
# /nbv/pose_lidar
# /nbv/cylinder_positions
```

### Ver publicación de pointcloud
```bash
ros2 topic echo /nbv/plant_pointcloud --once
# Debe mostrar header.frame_id = "world"
# Y datos en campo "point_step"
```

### Ver transformaciones
```bash
ros2 run tf2_tools view_frames
# O en RViz: Añadir display "TF" y ver el árbol
```

---

## 5. Configuración de nvblox

### Archivo de configuración
`/workspaces/isaac_ros-dev/install/nbv_ros2_bridge/share/nbv_ros2_bridge/config/nvblox/lidar_isaac.yaml`

Parámetros clave:
```yaml
global_frame: "plant_frame"  # Debe coincidir con frame del pointcloud
pose_frame: "plant_frame"
map_clearing_frame_id: "plant_frame"

lidar_width: 192
lidar_height: 70
lidar_vertical_fov_rad: 1.5708  # 90°

integrate_lidar: true
use_lidar: true
```

### Problemas comunes con nvblox

| Problema | Solución |
|----------|----------|
| "Last view not set" | Verificar que pointcloud tenga campo `time` y frame sea `plant_frame` |
| Mesh no aparece | Verificar que `/nvblox_node/mesh` se publique, reviar config YAML |
| Nube "muy chica" | Revisar `debug_vis=False` en sensor, evitar self-hits |
| nvblox crashea | Verificar que no haya `inf`/`NaN` en pointcloud |

---

## 6. Debugging en Terminal

### Logs del entorno (Isaac Lab)
Al ejecutar, verás:
```
[DEBUG STEP 100]
  hits_w sample: [[2.5, 1.2, 0.8]]  # Puntos válidos
  lidar_pos env_0: [2.737, 3.050, 1.246]
  maiz pos env_0:  [4.0, 3.5, 0.0]
  rayos validos:  8500/13440  # >0 es bueno
```

### Logs de nvblox
```
[nvblox_node] Started up nvblox node in frame plant_frame
[nvblox_node] Subscribing to: /nbv/plant_pointcloud
[nvblox_node] Got a new subscriber, sending entire map.
```

---

## 7. Personalización Rápida

### Cambiar número de posiciones del lidar
En `nbv_ppo_env_cfg.py` línea 90:
```python
nbv_n_positions = 100  # Cambiar a 50, 200, etc.
```

### Cambiar radio del cilindro
En `nbv_ppo_env_cfg.py` línea 88:
```python
nbv_cylinder_radius = 2.0  # En metros
```

### Cambiar FOV del lidar
En `nbv_ppo_env_cfg.py` línea 43:
```python
pattern_cfg=LidarPatternCfg(
    channels=70,
    vertical_fov_range=(-45, 45.0),  # ±45°
    horizontal_res=0.625,
    horizontal_fov_range=(-60.0, 60.0),  # ±60°
),
```

---

## 8. Estructura de Carpetas Documentada

```
/home/fondecyt/NBV/NBV_PPO/
├── source/NBV_PPO/
│   └── NBV_PPO/tasks/direct/nbv_ppo/
│       ├── nbv_ppo_env.py          # Entorno principal (800 líneas)
│       ├── nbv_ppo_env_cfg.py      # Configuración (96 líneas)
│       ├── pointnet.py              # Modelo PointNet
│       └── Proceso_lidar_poinnet.py
├── scripts/
│   └── skrl/train.py            # Script de entrenamiento
├── documentacion/
│   ├── 01_Resumen_General.md    # Este archivo
│   ├── 02_Detalles_Tecnicos.md   # Documentación técnica
│   └── 03_Guia_Rapida.md        # Guía rápida (este archivo)
└── install/                      # Paquete instalado
```

---

**Autor**: [Tu nombre]  
**Fecha**: Mayo 2026  
**Contacto**: [tu_email]
