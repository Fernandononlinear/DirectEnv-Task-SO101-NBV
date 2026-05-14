# Documentación NBV-PPO: Integración Lidar, ROS2 y Visualización

## Resumen Ejecutivo

Este proyecto implementa un entorno de aprendizaje por refuerzo (RL) en **Isaac Lab** para la tarea de **Next-Best-View (NBV)** en plantas de maíz. Utiliza un sensor lidar que se posiciona en múltiples ubicaciones cílindricas alrededor de la planta, procesa la nube de puntos con **PointNet**, y publica todos los datos via **ROS2** para visualización en **RViz** y reconstrucción 3D con **nvblox**.

---

## Arquitectura del Sistema

```
Isaac Lab (Python)
    ├── Entorno NBV-PPO (nbv_ppo_env.py)
    │   ├── Sensor: MultiMeshRayCaster (Lidar 192×70)
    │   ├── Planta: Maiz (USD model)
    │   ├── Lidar: XFormPrim (posicionable)
    │   └── ROS2 Bridge: Publica TFs, PointClouds, Markers
    │
    └── ROS2 Topics
        ├── /clock → Simulación
        ├── /tf → Transformaciones (world, base_link, plant_frame, lidar_frame)
        ├── /nbv/plant_pointcloud → Nube en world frame (nvblox)
        ├── /nbv/plant_pointcloud_fixed → Nube fija (debug)
        ├── /nbv/pose_lidar → Pose del lidar
        └── /nbv/cylinder_positions → Marcadores de posiciones (MarkerArray)
```

---

## Archivos Principales

| Archivo | Descripción |
|---------|-------------|
| `nbv_ppo_env.py` | Entorno principal: lidar, ROS2, visualización |
| `nbv_ppo_env_cfg.py` | Configuración: sensor, simulación, recompensas |
| `pointnet.py` | Modelo PointNet para segmentación semántica |
| `Proceso_lidar_poinnet.py` | Procesamiento de nube de puntos |

---

## Estructura del Entorno

### 1. Posiciones del Lidar (Cylinder Positions)
- **100 posiciones aleatorias** en un cilindro alrededor de la planta
- Radio: `2.0m`, Altura: `0.0 - 2.5m`
- Offset de la planta: `(0.0, 3.5, 0.0)`
- Generación: Método `_generate_cylinder_positions()` (línea 117)

```python
theta = np.random.uniform(0, 2 * np.pi, n)
z = np.random.uniform(0, self.cfg.nbv_cylinder_height, n)
self.cylinder_positions[:, 0] = radius * np.cos(theta) + offset[0]
self.cylinder_positions[:, 1] = radius * np.sin(theta) + offset[1]
self.cylinder_positions[:, 2] = z + offset[2]
```

### 2. Movimiento del Lidar
- Se usa `XFormPrim` para mover el prim `/World/envs/env_*/Lidar`
- Orientación calculada con `_compute_look_at_quat()` para mirar a la planta
- Posición actual: `self._current_position_idx` (índice en `cylinder_positions`)

### 3. Sensor Lidar (MultiMeshRayCaster)
- **Configuración** (`nbv_ppo_env_cfg.py` línea 38):
  - Patrón: `LidarPatternCfg` (192×70 puntos)
  - FOV: Horizontal ±60°, Vertical -45° a +45°
  - Max distance: 10.0m
  - `mesh_prim_paths`: Solo la planta (`/World/envs/env_.*/Maiz`)
  - `debug_vis=False` (evita self-hits)

---

## Publicación ROS2

### Transformaciones (TF)
1. **`world → base_link`**: Posición del origen del entorno
2. **`world → plant_frame`**: Posición de la planta (dinámico, se actualiza en reset)
3. **`base_link → lidar_frame`**: Posición actual del lidar (calculada con orientación look-at)

### Topics Principales
| Topic | Tipo | Frame | Descripción |
|-------|------|-------|-------------|
| `/clock` | `Clock` | - | Reloj de simulación |
| `/tf` | `TFMessage` | - | Transformaciones (world, base_link, plant_frame, lidar_frame) |
| `/nbv/plant_pointcloud` | `PointCloud2` | `world` | Nube de puntos organizada (192×70) |
| `/nbv/plant_pointcloud_fixed` | `PointCloud2` | `world` | Nube fija para debug |
| `/nbv/pose_lidar` | `PoseStamped` | `world` | Pose actual del lidar |
| `/nbv/cylinder_positions` | `MarkerArray` | `world` | 100 marcadores naranjas + posición actual verde |

### publicación de PointCloud
- **Método**: `_publish_pointcloud_world()` (línea 434)
- Los datos vienen de `self.lidar.data.ray_hits_w` (coordenadas world)
- Se convierten a `PointCloud2` organizado (192×70)
- Se añade campo `time` incremental por fila (necesario para nvblox)

```python
# Campo time: 0 a 20ms, incremental por fila
time_col = np.zeros((total, 1), dtype=np.float32)
for row in range(LIDAR_HEIGHT):
    time_col[row * LIDAR_WIDTH:(row + 1) * LIDAR_WIDTH] = (row / (LIDAR_HEIGHT - 1)) * 0.020
```

---

## Visualización en RViz

### Configuración Recomendada
1. **Fixed Frame**: `world` (o `plant_frame` según el topic)
2. **Displays a añadir**:
   - `PointCloud2` → Topic: `/nbv/plant_pointcloud`, Frame: `world`
   - `MarkerArray` → Topic: `/nbv/cylinder_positions`, Frame: `world`
   - `TF` → Ver transformaciones
   - `Axes` → Ver origenes de frames

### Marcadores en RViz
- **Naranjas** (100 esferas): Todas las posiciones posibles del lidar
  - Radio: 0.08m, Color: RGB(1.0, 0.5, 0.0), Alpha: 0.4
  - Persisten 30 segundos (`marker.lifetime`)
- **Verde** (1 esfera, id=999): Posición actual del lidar
  - Radio: 0.15m, Color: RGB(0.0, 1.0, 0.0), Alpha: 0.8

---

## Integración con nvblox (Reconstrucción 3D)

nvblox recibe el pointcloud en `world` frame y reconstruye la geometría:

1. **Launch file**: `nbv_full_stack.launch.py`
2. **Config nvblox**: `lidar_isaac.yaml`
   - `global_frame: plant_frame` (o `world`)
   - `lidar_width: 192`, `lidar_height: 70`
   - `esdf_mode: 3d`
3. **RViz plugins**: `nvblox_rviz_plugin/NvbloxMesh`, `nvblox_rviz_plugin/NvbloxVoxelBlockLayer`

### Requisitos para nvblox
- PointCloud2 debe tener campo `time` (escaneo no instantáneo)
- Frame debe coincidir con `global_frame` en config de nvblox
- Puntos válidos (no `inf` o `NaN`)

---

## PointNet: Segmentación Semántica

### Flujo de Procesamiento
1. **Lidar hits** → `hits_w` (world coords)
2. **Transformar a lidar_frame**: `lidar_local = hits_w - lidar_pos_w`
3. **Normalización**: Min-Max scaling por batch
4. **PointNet**: `seg_model(points_norm)` → logits (100 clases)
5. **Salida**: `seg_results` (shape: [num_envs, 13440])

### Arquitectura
- Input: 144 puntos (muestreados de 13440)
- Capas: Conv1D → MaxPool → FC → Softmax
- Output: Probabilidades por clase semántica

---

## Debugging y Diagnóstico

### Logs Periódicos (cada 100 steps)
```bash
[DEBUG STEP 100]
  hits_w sample: [[inf, inf, inf]]  # Problema: no hay hits!
  lidar_pos env_0: [2.737, 3.050, 1.246]
  maiz pos env_0:  [4.0, 3.5, 0.0]
  rayos validos:   0/13440  # ¡Ningún rayo golpea!
```

### Problemas Comunes y Soluciones
| Problema | Causas | Solución |
|----------|-------|----------|
| Pointcloud "muy chico" (3-8cm) | Lidar golpea su propia geometría | `debug_vis=False` en sensor cfg |
| Hits `inf` (no válidos) | Lidar no apunta a la planta | Verificar FOV y orientación |
| nvblox "Last view not set" | TF faltante o inválido | Publicar `world → plant_frame` correctamente |
| Marcadores no visibles en RViz | Frame incorrecto | Usar `frame_id='world'` para marcadores globales |

---

## Recompensas (Reward Function)

```python
total_reward = rew_step + rew_points + rew_classes
```
- `rew_step`: Penalización por paso (-0.01)
- `rew_points`: Recompensa por puntos válidos (0.001 × count)
- `rew_classes`: Bono por clases objetivo [1, 2, 3] (0.005 × count)

---

## Referencias
- Isaac Lab: https://isaac-sim.github.io/IsaacLab/
- nvblox: https://nvblox-isaac.github.io/
- PointNet: https://arxiv.org/abs/1612.00593
- ROS2 Jazzy: https://docs.ros.org/en/jazzy/

---

**Fecha**: Mayo 2026  
**Autor**: [Tu nombre]  
**Path del proyecto**: `/home/fondecyt/NBV/NBV_PPO`
