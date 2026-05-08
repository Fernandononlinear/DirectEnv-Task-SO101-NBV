# Guía Rápida: Debuggear TF Tree con Herramientas ROS2

## Opción 1: Capturar TFs a Archivo (Manual)

### Capturar TF Dinámico (/tf)
```bash
# Terminal 3 (mientras simulación corre)
cd /home/fondecyt/NBV/NBV_PPO
timeout 60 ros2 topic echo /tf > tf_dinamico.txt 2>&1
# O usar script:
./scripts/capturar_tf_simple.sh
```

### Capturar TF Estático (/tf_static)
```bash
cd /home/fondecyt/NBV/NBV_PPO
timeout 10 ros2 topic echo /tf_static > tf_estatico.txt 2>&1
```

### Capturar Ambos Simultáneamente
```bash
cd /home/fondecyt/NBV/NBV_PPO
(timeout 60 ros2 topic echo /tf 2>&1 | tee tf_dinamico.txt) &
(timeout 60 ros2 topic echo /tf_static 2>&1 | tee tf_estatico.txt) &
```

---

## Opción 2: Ver Árbol TF Visual (PDF)

```bash
cd /home/fondecyt/NBV/NBV_PPO
ros2 run tf2_tools view_frames.py
# Genera: frames.pdf en el directorio actual
evince frames.pdf &
```

---

## Opción 3: Usar Scripts Automatizados

### Script Completo (ya creado)
```bash
cd /home/fondecyt/NBV/NBV_PPO/scripts
./capturar_tfs.sh
```

### Script Simple
```bash
cd /home/fondecyt/NBV/NBV_PPO/scripts
./capturar_tf_simple.sh
```

---

## Opción 4: Ver TFs en Tiempo Real

### Ver todos los mensajes TF
```bash
ros2 topic echo /tf
```

### Ver TF específico (transformación)
```bash
# Sintaxis: ros2 run tf2_ros tf2_echo [target_frame] [source_frame]
ros2 run tf2_ros tf2_echo plant_frame lidar_frame
ros2 run tf2_ros tf2_echo plant_frame base_link
ros2 run tf2_ros tf2_echo world base_link
```

---

## Opción 5: Listar TFs Publicados

```bash
# Ver qué frames están disponibles
ros2 topic echo /tf | grep "child_frame_id"
ros2 topic echo /tf_static | grep "child_frame_id"
```

---

## Ejemplo de Análisis

### Lo que deberías ver en `tf_dinamico.txt`:
```
header:
  stamp:
    sec: 1234567890
  frame_id: "gripper_link"
child_frame_id: "lidar_frame"
transform:
  translation:
    x: -1.263
    y: 5.05
    z: 1.246
  rotation:
    x: 0.442
    y: -0.552
    z: 0.0
    w: 0.707
---
header:
  stamp:
    sec: 1234567891
  frame_id: "world"
child_frame_id: "base_link"
transform:
  translation:
    x: 4.000
    y: -2.000
    z: 0.000
  rotation:
    x: 0.0
    y: 0.0
    z: 0.0
    w: 1.0
```

---

## Comandos Útiles

### Ver topics activos
```bash
ros2 topic list | grep tf
# Debería mostrar: /tf, /tf_static
```

### Ver frecuencia de TFs
```bash
ros2 topic hz /tf
ros2 topic hz /tf_static
```

### Ver estructura de un mensaje TF
```bash
ros2 topic info /tf
ros2 interface show geometry_msgs/msg/TransformStamped
```

---

## Solución de Problemas

### Si no ves `/tf` o `/tf_static`:
1. Verifica que `robot_state_publisher` NO esté corriendo
2. Verifica que Isaac Lab esté publicando TFs
3. Verifica que el nodo `_ros_node` esté activo:
   ```bash
   ros2 node list | grep isaac
   ```

### Si los TFs no coinciden con el debug:
1. Compara `tf_dinamico.txt` con la salida de `[DEBUG FRAMES]`
2. Verifica que `lidar_pos_w` coincida con la posición publicada en TF
3. Usa `tf2_echo` para ver transformaciones específicas

---

## Archivos Generados

| Archivo | Descripción |
|---------|--------------|
| `tf_dinamico.txt` | TF dinámico (/tf) - se actualiza cada paso |
| `tf_estatico.txt` | TF estático (/tf_static) - solo una vez |
| `todos_los_tfs.txt` | Ambos combinados |
| `frames.pdf` | Visualización del árbol TF completo |
