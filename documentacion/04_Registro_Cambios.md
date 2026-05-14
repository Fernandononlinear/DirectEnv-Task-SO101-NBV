# Registro de Cambios y Correcciones

## Historial de Problemas y Soluciones

### Problema 1: Pointcloud "Muy Chico" (3-8cm en lugar de 2-3m)

**Síntomas**:
```
[DEBUG PTS] Distance min: 0.0355m, max: 0.0856m
[DEBUG] rayos validos: 0/13440
hits_w sample: [[inf, inf, inf]]
```

**Causa raíz**: El lidar estaba golpeando su propia geometría de visualización (debug_vis).

**Solución**:
```python
# nbv_ppo_env_cfg.py, línea 53
MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
    # ...
    debug_vis=False,  # ← Cambiar de True a False
)
```

**Por qué funciona**: `debug_vis=True` crea meshes de debug alrededor del sensor que interceptan los rayos a ~3-8cm en lugar de dejarlos pasar hasta la planta a 2-3m.

---

### Problema 2: Marcadores no Visibles en RViz (plant_frame)

**Síntomas**:
- Marcadores visibles cuando RViz Fixed Frame = `world`
- Error "no transform from world to plant_frame" cuando Fixed Frame = `plant_frame`

**Causa raíz**: Los marcadores se publicaban con `frame_id = 'world'`, pero el árbol TF no tiene una conexión directa `world → plant_frame` cuando se usa el frame dinámico.

**Solución**:
```python
# nbv_ppo_env.py, método _publish_cylinder_markers()
marker = Marker()
marker.header.frame_id = 'world'  # ← Usar world para marcadores globales
marker.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
# ...
rel_pos = pos - plant_frame_world  # Solo para cálculos internos
marker.pose.position.x = float(pos_world[0])  # Usar coordenadas world directamente
```

**Alternativa probada** (no funcional):
- Cambiar a `frame_id = 'plant_frame'` → Requiere TF válido que no siempre existe

---

### Problema 3: nvblox "Last view not set"

**Síntomas**:
```
[nvblox_node-1] Last view not set for sensor type. Decaying all voxels
```

**Causa raíz**: 
1. PointCloud2 no tenía campo `time` (nvblox requiere scan_duration > 0)
2. TF faltante entre `world` y `plant_frame`

**Solución - Paso 1**: Añadir campo time incremental
```python
# nbv_ppo_env.py, método _publish_pointcloud_world()
time_col = np.zeros((total, 1), dtype=np.float32)
for row in range(LIDAR_HEIGHT):
    time_col[row * LIDAR_WIDTH:(row + 1) * LIDAR_WIDTH] = (row / (LIDAR_HEIGHT - 1)) * 0.020

pts_with_time = np.ascontiguousarray(np.concatenate([pts, time_col], axis=1))
```

**Solución - Paso 2**: Publicar TFs correctas
```python
# nbv_ppo_env.py
def _get_observations(self):
    if self._ros_enabled:
        stamp = self._ros_node.get_clock().now().to_msg()
        self._publish_world_tf(stamp)           # world existe como raíz
        self._publish_plant_tf_dynamic(stamp)   # world → plant_frame (dinámico)
        self._publish_lidar_tf_real(stamp)      # world → lidar_frame (real)
        self._publish_pointcloud_world(hits_w, stamp)   # en world frame
```

---

### Problema 4: Lidar no Golpea la Planta (Hits = inf)

**Síntomas**:
```
[DEBUG STEP 100]
  hits_w sample: [[inf, inf, inf]]
  rayos validos:   0/13440
```

**Causas posibles**:
1. **FOV no cubre la dirección a la planta**
   - Verificar con `_compute_look_at_quat()`
   - Revisar `vertical_fov_range` y `horizontal_fov_range`

2. **mesh_prim_paths no incluye la planta correctamente**
   ```python
   mesh_prim_paths=["/World/envs/env_.*/Maiz"]  # Regex debe coincidir
   ```

3. **Lidar apuntando en dirección equivocada**
   - Debug: Calcular ángulos hacia la planta
   ```python
   vec_to_maiz = maiz_pos - lidar_pos
   dist = np.linalg.norm(vec_to_maiz)
   elev_deg = np.degrees(np.arcsin(vec_to_maiz[2] / dist))
   az_deg = np.degrees(np.arctan2(vec_to_maiz[1], vec_to_maiz[0]))
   print(f"Dirección planta: elev={elev_deg}°, az={az_deg}°")
   ```

---

## Cambios de Código Realizados

### 1. nbv_ppo_env_cfg.py

#### Cambio: debug_vis=False
```diff
MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
     prim_path="/World/envs/env_.*/Lidar",
     mesh_prim_paths=["/World/envs/env_.*/Maiz"],
     update_period=0.02,
     max_distance=10.0,
     pattern_cfg=LidarPatternCfg(
         channels=70,
         vertical_fov_range=(-45, 45.0),
         horizontal_res=0.625,
         horizontal_fov_range=(-60.0, 60.0),
     ),
     offset=RayCasterCfg.OffsetCfg(
         pos=(0.0, 0.0, 0.0),
         rot=(1.0, 0.0, 0.0, 0.0)
     ),
-    debug_vis=True,
+    debug_vis=False,  # Evita self-hits
)
```

#### Cambio (Opciónal): Añadir suelo al raycast
```python
MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
     # ...
     mesh_prim_paths=[
         "/World/envs/env_.*/Maiz",      # La planta
         "/World/ground",                  # El suelo
     ],
)
```

---

### 2. nbv_ppo_env.py

#### Nuevo método: _publish_cylinder_markers()
```python
def _publish_cylinder_markers(self, stamp=None):
    """Publica marcadores ROS para todas las posiciones posibles del cilindro"""
    from visualization_msgs.msg import Marker, MarkerArray
    from builtin_interfaces.msg import Duration
    
    if not hasattr(self, '_cylinder_marker_pub'):
        self._cylinder_marker_pub = self._ros_node.create_publisher(
            MarkerArray, '/nbv/cylinder_positions', 10
        )
    
    marker_array = MarkerArray()
    origin = self.scene.env_origins[0].cpu().numpy()
    
    # Publicar todas las posiciones del cilindro como esferas
    for i, pos_local in enumerate(self.cylinder_positions):
        pos_world = pos_local + origin
        
        marker = Marker()
        marker.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        marker.header.frame_id = 'world'
        marker.ns = 'cylinder_positions'
        marker.id = i
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(pos_world[0])
        marker.pose.position.y = float(pos_world[1])
        marker.pose.position.z = float(pos_world[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.08
        marker.scale.y = 0.08
        marker.scale.z = 0.08
        marker.color.r = 1.0
        marker.color.g = 0.5
        marker.color.b = 0.0
        marker.color.a = 0.4
        marker.lifetime = Duration(sec=30)
        marker_array.markers.append(marker)
    
    # Marcador para la posición actual del lidar
    if hasattr(self, '_current_position_idx'):
        current_pos = self.cylinder_positions[self._current_position_idx] + origin
        marker = Marker()
        marker.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        marker.header.frame_id = 'world'
        marker.ns = 'current_lidar_pos'
        marker.id = 999
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(current_pos[0])
        marker.pose.position.y = float(current_pos[1])
        marker.pose.position.z = float(current_pos[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.15
        marker.scale.y = 0.15
        marker.scale.z = 0.15
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.8
        marker.lifetime = Duration(sec=30)
        marker_array.markers.append(marker)
    
    self._cylinder_marker_pub.publish(marker_array)
```

#### Cambio: _publish_pointcloud_world() - Añadir campo time
```python
def _publish_pointcloud_world(self, hits_w, stamp=None):
    # ...
    time_col = np.zeros((total, 1), dtype=np.float32)
    for row in range(LIDAR_HEIGHT):
        time_col[row * LIDAR_WIDTH:(row + 1) * LIDAR_WIDTH] = (row / (LIDAR_HEIGHT - 1)) * 0.020
    
    pts_with_time = np.ascontiguousarray(np.concatenate([pts, time_col], axis=1))
    
    msg = PointCloud2()
    msg.header.frame_id = 'world'
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),  # ← NUEVO
    ]
    msg.point_step = 16  # ← Ahora 16 (era 12)
```

#### Integración en _get_observations()
```python
def _get_observations(self) -> dict:
    # ...
    if self._ros_enabled:
        try:
            stamp = self._ros_node.get_clock().now().to_msg()
            self._publish_world_tf(stamp)
            self._publish_plant_tf_dynamic(stamp)
            self._publish_lidar_tf_real(stamp)
            self._publish_lidar_pose(stamp)
            self._publish_pointcloud_world(hits_w, stamp)  # ← NUEVO
            self._publish_cylinder_markers(stamp)       # ← NUEVO
        except Exception as e:
            print(f"[ROS2] Error publicando: {e}")
```

---

## Checklist de Verificación

### ✅ Antes de ejecutar
- [ ] `debug_vis=False` en sensor config
- [ ] `mesh_prim_paths` incluye la planta (`/World/envs/env_.*/Maiz`)
- [ ] Topics ROS2 creados en `__init__()`

### ✅ Durante ejecución
- [ ] Terminal muestra: `lidar_pos env_0: [x, y, z]`
- [ ] `rayos validos: > 0/13440`
- [ ] RViz muestra nube de puntos en `/nbv/plant_pointcloud`
- [ ] RViz muestra marcadores en `/nbv/cylinder_positions`
- [ ] nvblox no muestra "Last view not set"

### ✅ Debugging
- [ ] Calcular dirección a planta (elev, az)
- [ ] Verificar que FOV cubre la dirección
- [ ] Revisar TFs en RViz (`world → plant_frame → lidar_frame`)

---

## Archivos de Documentación Creados

| Archivo | Descripción | Ruta |
|---------|-------------|------|
| `01_Resumen_General.md` | Visión general, arquitectura, ROS2 topics | `/home/fondecyt/NBV/NBV_PPO/documentacion/01_Resumen_General.md` |
| `02_Detalles_Tecnicos.md` | Código detallado, métodos, configuración | `/home/fondecyt/NBV/NBV_PPO/documentacion/02_Detalles_Tecnicos.md` |
| `03_Guia_Rapida.md` | Inicio rápido, RViz setup, comandos | `/home/fondecyt/NBV/NBV_PPO/documentacion/03_Guia_Rapida.md` |
| `04_Registro_Cambios.md` | Este archivo - historial y correcciones | `/home/fondecyt/NBV/NBV_PPO/documentacion/04_Registro_Cambios.md` |

---

**Fecha**: Mayo 2026  
**Autor**: [Tu nombre]  
**Contacto**: [tu_email]
