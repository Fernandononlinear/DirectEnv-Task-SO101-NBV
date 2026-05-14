# Detalles Técnicos: NBV-PPO Env

## 1. Configuración del Sensor Lidar

### MultiMeshRayCasterCfg (`nbv_ppo_env_cfg.py`)

```python
MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
    prim_path="/World/envs/env_.*/Lidar",
    mesh_prim_paths=["/World/envs/env_.*/Maiz"],  # Solo la planta
    update_period=0.02,      # 50 Hz
    max_distance=10.0,       # Máximo alcance
    pattern_cfg=LidarPatternCfg(
        channels=70,              # Filas verticales
        vertical_fov_range=(-45, 45.0),  # ±45° vertical
        horizontal_res=0.625,    # Resolución horizontal
        horizontal_fov_range=(-60.0, 60.0),  # ±60° horizontal
    ),
    offset=RayCasterCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0)
    ),
    debug_vis=False,  # CRÍTICO: Evita self-hits
)
```

### Parámetros Clave
- **mesh_prim_paths**: Define qué mallas intersecta el raycaster
  - `/World/envs/env_.*/Maiz`: La planta (regex para todos los envs)
  - Para incluir suelo: Añadir `/World/ground`
- **debug_vis=False**: Deshabilita meshes de debug que causan self-hits a 3-8cm

---

## 2. Movimiento del Lidar

### _apply_action() - Posicionamiento (línea 275)

```python
def _apply_action(self) -> None:
    idx = torch.argmax(self.actions, dim=-1)
    
    for env_idx in range(self.num_envs):
        pos_idx = idx[env_idx].item()
        pos = self.cylinder_positions[pos_idx].copy()
        
        origin = self.scene.env_origins[env_idx].cpu().numpy()
        world_pos = pos + origin  # Coordenadas world
        
        # Calcular dirección hacia la planta + ruido
        maiz_pos = self._plant_pos_w[env_idx].cpu().numpy()
        direction = maiz_pos - world_pos
        random_offset = np.random.uniform(-0.05, 0.05, size=3)
        target_with_offset = maiz_pos + random_offset
        direction = target_with_offset - world_pos
        
        # Calcular quaternion look-at
        quat = self._compute_look_at_quat(direction)
        
        # Mover el prim XFormPrim
        XFormPrim(
            f"/World/envs/env_{env_idx}/Lidar",
            positions=torch.tensor(world_pos, dtype=torch.float32, device=self.device).unsqueeze(0),
            orientations=torch.tensor(quat, dtype=torch.float32, device=self.device).unsqueeze(0)
        )
        
        self._current_position_idx = pos_idx
```

### _compute_look_at_quat() - Orientación (línea 137)

```python
def _compute_look_at_quat(self, direction):
    direction = direction / (np.linalg.norm(direction) + 1e-8)
    forward = np.array([1.0, 0.0, 0.0])  # +X es forward en Isaac Lab
    cross = np.cross(forward, direction)
    dot = float(np.dot(forward, direction))
    
    if np.linalg.norm(cross) < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0]) if dot > 0 else np.array([0.0, 0.0, 1.0, 0.0])
    
    cross_norm = np.linalg.norm(cross)
    w = np.sqrt((1 + dot) * 2) / 2
    xyz = cross / cross_norm * w
    return np.array([w, xyz[0], xyz[1], xyz[2]])
```

---

## 3. Publicación de Transformaciones (TF)

### Árbol de TF
```
world (raíz)
├── base_link (origen del entorno)
│   └── lidar_frame (posición actual del lidar)
└── plant_frame (posición de la planta, fija)
```

### _publish_lidar_tf_real() - Lidar TF (línea 190)

```python
def _publish_lidar_tf_real(self, stamp=None):
    """Publica world → lidar_frame usando posición REAL del lidar"""
    lidar_pos = self.lidar.data.pos_w[0].cpu().numpy()
    lidar_quat = self.lidar.data.quat_w[0].cpu().numpy()  # (w, x, y, z)
    
    tf_msg = TransformStamped()
    tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
    tf_msg.header.frame_id = 'world'
    tf_msg.child_frame_id = 'lidar_frame'
    
    # Posición
    tf_msg.transform.translation.x = float(lidar_pos[0])
    tf_msg.transform.translation.y = float(lidar_pos[1])
    tf_msg.transform.translation.z = float(lidar_pos[2])
    
    # Isaac Lab (w,x,y,z) → ROS (x,y,z,w)
    tf_msg.transform.rotation.x = float(lidar_quat[1])
    tf_msg.transform.rotation.y = float(lidar_quat[2])
    tf_msg.transform.rotation.z = float(lidar_quat[3])
    tf_msg.transform.rotation.w = float(lidar_quat[0])
    
    self._tf_broadcaster.sendTransform(tf_msg)
```

### _publish_plant_tf_dynamic() - Plant Frame (línea 214)

```python
def _publish_plant_tf_dynamic(self, stamp=None):
    """Publica world → plant_frame (dinámico, se mueve en reset)"""
    plant_pos = self._plant_pos_w[0].cpu().numpy()
    
    tf_msg = TransformStamped()
    tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
    tf_msg.header.frame_id = 'world'
    tf_msg.child_frame_id = 'plant_frame'
    tf_msg.transform.translation.x = float(plant_pos[0])
    tf_msg.transform.translation.y = float(plant_pos[1])
    tf_msg.transform.translation.z = float(plant_pos[2])
    tf_msg.transform.rotation.w = 1.0  # Sin rotación
    self._tf_broadcaster.sendTransform(tf_msg)
```

---

## 4. Procesamiento de PointCloud

### _get_observations() - Flujo Principal (línea 302)

```python
def _get_observations(self) -> dict:
    hits_w = self.lidar.data.ray_hits_w  # [num_envs, 13440, 3] en world coords
    
    # Transformar a lidar_frame para PointNet
    lidar_pos = self.lidar.data.pos_w.unsqueeze(1)  # [num_envs, 1, 3]
    lidar_local = hits_w - lidar_pos  # Restar posición
    
    # Procesar con PointNet en batches (evitar OOM)
    batch_size = 2
    all_seg_results = []
    for i in range(0, self.num_envs, batch_size):
        end_idx = min(i + batch_size, self.num_envs)
        batch = lidar_local[i:end_idx]  # [batch, 13440, 3]
        
        # Normalización min-max por batch
        min_val = batch.min(dim=1, keepdim=True)[0]
        max_val = batch.max(dim=1, keepdim=True)[0]
        denom = max_val - min_val
        denom[denom == 0] = 1.0
        points_norm = (batch - min_val) / denom
        points_norm = points_norm.transpose(2, 1).to(self.device)  # [batch, 3, 13440]
        
        with torch.no_grad():
            logits, _, _ = self.seg_model(points_norm)  # PointNet
            seg_labels = torch.argmax(logits, dim=2)  # [batch, 13440]
            all_seg_results.append(seg_labels)
    
    seg_results = torch.cat(all_seg_results, dim=0)
    self.clases_predichas = seg_results.clone()
    
    # Observación: aplanar y normalizar a [0, 1]
    seg_obs_flat = (seg_results.float() / (self.cfg.num_classes - 1.0)).view(self.num_envs, -1)
    return {"policy": seg_obs_flat}
```

---

## 5. Publicación de PointCloud para ROS2/nvblox

### _publish_pointcloud_world() - Para nvblox (línea 434)

```python
def _publish_pointcloud_world(self, hits_w, stamp=None):
    """Publica nube en world frame (sin transformar)"""
    from sensor_msgs.msg import PointCloud2, PointField
    
    LIDAR_HEIGHT = 70
    LIDAR_WIDTH = 192
    total = LIDAR_HEIGHT * LIDAR_WIDTH  # = 13440
    
    # hits_w[0] ya está en world coordinates
    pts = hits_w[0].cpu().numpy().astype(np.float32)
    
    # Padding si faltan puntos
    if pts.shape[0] < total:
        pad = np.full((total - pts.shape[0], 3), np.nan, dtype=np.float32)
        pts = np.vstack([pts, pad])
    else:
        pts = pts[:total]
    pts[~np.isfinite(pts)] = np.nan
    
    valid_count = np.isfinite(pts).all(axis=1).sum()
    if valid_count < 10:
        return  # No publicar si muy pocos puntos válidos
    
    # Campo time: incremental por fila (0 a 20ms)
    # CRÍTICO para que nvblox tenga scan_duration > 0
    time_col = np.zeros((total, 1), dtype=np.float32)
    for row in range(LIDAR_HEIGHT):
        time_col[row * LIDAR_WIDTH:(row + 1) * LIDAR_WIDTH] = (row / (LIDAR_HEIGHT - 1)) * 0.020
    
    pts_with_time = np.ascontiguousarray(np.concatenate([pts, time_col], axis=1))
    
    msg = PointCloud2()
    msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
    msg.header.frame_id = 'world'  # Debe coincidir con nvblox global_frame
    msg.height = LIDAR_HEIGHT
    msg.width = LIDAR_WIDTH
    msg.is_dense = False
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 16
    msg.row_step = 16 * LIDAR_WIDTH
    msg.data = pts_with_time.tobytes()
    
    self._pc_pub.publish(msg)
```

---

## 6. Marcadores en RViz

### _publish_cylinder_markers() - Posiciones posibles (línea 645)

```python
def _publish_cylinder_markers(self, stamp=None):
    """Publica marcadores para todas las posiciones del cilindro"""
    from visualization_msgs.msg import Marker, MarkerArray
    from builtin_interfaces.msg import Duration
    
    if not hasattr(self, '_cylinder_marker_pub'):
        self._cylinder_marker_pub = self._ros_node.create_publisher(
            MarkerArray, '/nbv/cylinder_positions', 10
        )
    
    marker_array = MarkerArray()
    origin = self.scene.env_origins[0].cpu().numpy()
    
    # 100 marcadores naranjas: posiciones posibles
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
        marker.lifetime = Duration(sec=30)  # Persistir 30s
        marker_array.markers.append(marker)
    
    # Marcador verde: posición actual del lidar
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

### Uso en RViz
1. Añadir display **MarkerArray**
2. Topic: `/nbv/cylinder_positions`
3. Fixed Frame: `world`
4. Ver 100 esferas naranjas (posiciones) + 1 verde (actual)

---

## 7. Debugging

### Logs de diagnóstico (cada 100 steps)

```python
if self.common_step_counter % 100 == 0:
    env_idx = 0
    lidar_pos = self.lidar.data.pos_w[env_idx].cpu().numpy()
    maiz_pos = self._plant_pos_w[env_idx].cpu().numpy()
    
    print(f"LIDAR pos:  {lidar_pos}")
    print(f"MAIZ pos:   {maiz_pos}")
    print(f"Distancia:  {np.linalg.norm(maiz_pos - lidar_pos):.3f} m")
    print(f"Rayos válidos: {torch.isfinite(hits_w[0]).all(dim=-1).sum()}/13440")
```

### Problemas frecuentes

#### 1. Pointcloud "muy chico" (3-8cm en lugar de 2-3m)
**Causa**: Lidar golpea su propia geometría de debug  
**Solución**: `debug_vis=False` en sensor config

#### 2. Todos los hits son `inf`
**Causa**: Lidar no apunta a la planta o FOV no cubre la dirección  
**Solución**: Verificar `_compute_look_at_quat()` y FOV del sensor

#### 3. nvblox "Last view not set"
**Causa**: TF faltante o pointcloud sin campo `time`  
**Solución**: Publicar `world → plant_frame`, añadir campo time incremental

---

## 8. Rewards

```python
def _get_rewards(self) -> torch.Tensor:
    scale_step_penalty = self.cfg.rew_scale_alive      # -0.01
    scale_points_seen = self.cfg.rew_scale_points    # 0.001
    scale_target_class = self.cfg.rew_scale_classes  # 0.005
    
    # Penalización por paso
    rew_step = torch.full((self.num_envs,), scale_step_penalty, device=self.device)
    
    # Recompensa por puntos válidos (vistos)
    hits_w = self.lidar.data.ray_hits_w
    valid_hits_mask = torch.isfinite(hits_w).all(dim=-1)
    valid_points_count = valid_hits_mask.sum(dim=-1).float()
    rew_points = valid_points_count * scale_points_seen
    
    # Bono por clases objetivo (1, 2, 3)
    rew_classes = torch.zeros(self.num_envs, device=self.device)
    if hasattr(self, 'clases_predichas'):
        target_classes = [1, 2, 3]
        mask_clases = torch.zeros_like(valid_hits_mask)
        for target in target_classes:
            mask_clases |= (self.clases_predichas == target)
        target_points_count = (mask_clases & valid_hits_mask).sum(dim=-1).float()
        rew_classes = target_points_count * scale_target_class
    
    return rew_step + rew_points + rew_classes
```

---

**Archivo**: `/home/fondecyt/NBV/NBV_PPO/documentacion/02_Detalles_Tecnicos.md`
