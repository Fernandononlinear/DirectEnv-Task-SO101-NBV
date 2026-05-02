# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform
from isaaclab.utils.math import quat_from_angle_axis
from isaaclab.assets import RigidObject
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import LidarPatternCfg
from .Proceso_lidar_poinnet import pointnet_process
from .pointnet import PointNetSegHead
import open3d as o3d
import numpy as np
import os
import matplotlib.pyplot as plt
import threading





from .nbv_ppo_env_cfg import NbvPpoEnvCfg


class NbvPpoEnv(DirectRLEnv):
    cfg: NbvPpoEnvCfg

    # nbv_ppo_env.py — sección __init__ unificada y corregida

    def __init__(self, cfg: NbvPpoEnvCfg, render_mode: str | None = None, **kwargs):

            # ================================================================
            # AHORA SÍ: LLAMAR AL CONSTRUCTOR BASE DE ISAACLAB
            # ================================================================
            super().__init__(cfg, render_mode, **kwargs)
            print(f"[DEBUG] maiz default_root_state[0]: {self.maiz.data.default_root_state[0].cpu().numpy()}")

            # ================================================================
            # 1. INICIALIZACIÓN DE BUFFERS Y MODELO POINTNET
            # ================================================================
            # Inicialización del buffer para contar movimientos (reseteado cada episodio)
            #contador de movimientos para penalización (se puede mover a cfg?)
            self.movement_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

            # Carga del modelo de segmentación PointNet
            print(f"El entorno se está ejecutando en: {self.device}")
            self.seg_model = PointNetSegHead(
                num_points=self.cfg.num_points_lidar, 
                m=self.cfg.num_classes
            ).to(self.device)
            
            # Cargando pesos (.pth)
            try:
                path_pesos = "/home/fondecyt/NBV/NBV_PPO/source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/best_model.pth"
                self.seg_model.load_state_dict(
                    torch.load(path_pesos, map_location=self.device, weights_only=False)
                )
                print("¡ÉXITO! Pesos de PointNet cargados correctamente.")
            except Exception as e:
                print(f"ERROR cargando pesos: {e}")

            # ================================================================
            # 2. CONFIGURACIÓN DEL ROBOT
            # ================================================================
            # Buscar el índice del joint
            self.motor_idxs, _ = self.robot.find_joints(".*")
            # Buffers para acciones y metas
            self.target_pos = self.robot.data.default_joint_pos.clone()

            # ================================================================
            # 3. ENCENDER LA EXTENSIÓN DE ROS 2 USANDO EL NÚCLEO DE OMNIVERSE
            # ================================================================
            import omni.kit.app
            manager = omni.kit.app.get_app().get_extension_manager()
            manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
            manager.set_extension_enabled_immediate("omni.graph.action", True)
        

            # ================================================================
            # 4. INICIALIZACIÓN ROBUSTA DE ROS 2 (PUBLISHERS Y TFS)
            # ================================================================
            self._ros_enabled = False
            try:
                import rclpy
                from rclpy.node import Node
                from sensor_msgs.msg import PointCloud2, PointField
                from geometry_msgs.msg import PoseStamped, TransformStamped
                from std_msgs.msg import Header, Float32MultiArray
                from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
                import sensor_msgs_py.point_cloud2 as pc2
                from nav_msgs.msg import OccupancyGrid
                from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
                from sensor_msgs.msg import JointState
                from rosgraph_msgs.msg import Clock


                # Manejo del wrapper de Isaac Sim para rclpy
                try:
                    if not rclpy.ok():
                        rclpy.init()
                except Exception:
                    # Si rclpy.ok() lanza AttributeError, asumimos que Isaac Sim ya lo inicializó
                    pass

                #nodo ROS2 para publicar estados y datos de isaaclab
                self._ros_node = rclpy.create_node('isaac_lab_nbv_publisher')
                

                qos_sensor = QoSProfile(
                    reliability=ReliabilityPolicy.RELIABLE,   # sensor_data standard
                    durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=1
                    )


                
                self._joint_names = [
                    'shoulder_pan', 'shoulder_lift', 'elbow_flex',
                    'wrist_flex', 'wrist_roll', 'gripper'
                ]

                #publisher para el estado de los joints para robot_state_publisher de ROS2 
                self._joint_state_pub = self._ros_node.create_publisher(
                    JointState, '/joint_states', 10
                )


                #los 4 nodos que tiene que estar publicando isaac para nvblox
                #clock, pointcloud, pose, tf

                self._clock_pub = self._ros_node.create_publisher(
                    Clock, '/clock', 10
                )
                self._pose_pub = self._ros_node.create_publisher(
                    PoseStamped, '/nbv/pose_lidar', qos_sensor
                )
                # Publishers
                self._pc_pub = self._ros_node.create_publisher(
                    PointCloud2, '/nbv/plant_pointcloud', qos_sensor
                )
                print("[ROS2] ✅ Publisher para /clock creado")
                print("[ROS2] ✅ Publisher para /nbv/pose_lidar creado")
                print("[ROS2] ✅ Publisher para /nbv/plant_pointcloud creado")
                # TF Broadcaster para la base del robot (si es necesario)
                self._tf_broadcaster = TransformBroadcaster(self._ros_node)
                print("[ROS2] ✅ Publisher para /tf creado")

                # StaticTransformBroadcaster para plant_frame (frame fijo en la planta)
                self._static_tf_broadcaster = StaticTransformBroadcaster(self._ros_node)
                self._plant_tf_published = False
                print("[ROS2] ✅ StaticTransformBroadcaster para plant_frame creado")

                
               



                # Hilo para spin (no bloqueante)
                self._ros_thread = threading.Thread(
                    target=rclpy.spin, 
                    args=(self._ros_node,), 
                    daemon=True
                )
                self._ros_thread.start()

                self._ros_enabled = True
                print("[ROS2] ✅ Nodo ROS2 inicializado correctamente (JAZZY)")
                print("[ROS2] ✅ TF: world → base_link publicado")

            except Exception as e:
                print(f"[ROS2] ⚠️  ROS2 no disponible, continuando sin bridge: {e}")
                self._ros_enabled = False

            # ================================================================
            # FIN DEL __init__
            # ================================================================



    def _publish_robot_base_tf(self, stamp=None):
        from geometry_msgs.msg import TransformStamped
        robot_pos  = self.robot.data.root_pos_w[0]
        robot_quat = self.robot.data.root_quat_w[0]
        tf_msg = TransformStamped()
        tf_msg.header.stamp    = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id  = 'base_link'
        tf_msg.transform.translation.x = float(robot_pos[0])
        tf_msg.transform.translation.y = float(robot_pos[1])
        tf_msg.transform.translation.z = float(robot_pos[2])
        tf_msg.transform.rotation.w = float(robot_quat[0])
        tf_msg.transform.rotation.x = float(robot_quat[1])
        tf_msg.transform.rotation.y = float(robot_quat[2])
        tf_msg.transform.rotation.z = float(robot_quat[3])
        self._tf_broadcaster.sendTransform(tf_msg)

    def _publish_plant_tf(self, stamp=None):
        """Publica transform estático world → plant_frame en la posición del maíz."""
        from geometry_msgs.msg import TransformStamped
        if self._plant_tf_published:
            return

        maiz_pos = self.maiz.data.root_pos_w[0]
        tf_msg = TransformStamped()
        tf_msg.header.stamp    = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id  = 'plant_frame'
        tf_msg.transform.translation.x = float(maiz_pos[0])
        tf_msg.transform.translation.y = float(maiz_pos[1])
        tf_msg.transform.translation.z = float(maiz_pos[2])
        tf_msg.transform.rotation.w = 1.0
        tf_msg.transform.rotation.x = 0.0
        tf_msg.transform.rotation.y = 0.0
        tf_msg.transform.rotation.z = 0.0
        self._static_tf_broadcaster.sendTransform(tf_msg)
        self._plant_tf_published = True
        print(f"[ROS2] ✅ plant_frame publicado en world: x={maiz_pos[0]:.3f}, y={maiz_pos[1]:.3f}, z={maiz_pos[2]:.3f}")

    def setup_ros2_tf_graph(self):
        import omni.graph.core as og
        import omni.usd
        from pxr import UsdGeom

        # 1. Obtener el escenario
        stage = omni.usd.get_context().get_stage()
        if not stage:
            print("[ROS2] ⚠️ No hay escenario cargado aún.")
            return

        # 2. Forzar la creación del Prim padre (/World) si no existe
        if not stage.GetPrimAtPath("/World"):
            UsdGeom.Xform.Define(stage, "/World")

        keys = og.Controller.Keys

        # 4. Crear el grafo de ROS 2
        try:
            (graph, nodes, _, _) = og.Controller.edit(
                {"graph_path": "/World/ActionGraph", "evaluator_name": "execution"},
                {
                    keys.CREATE_NODES: [
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                    ],
                    keys.CONNECT: [
                        ("OnPlaybackTick.outputs:tick", "PublishTF.inputs:execIn"),
                    ],
                    keys.SET_VALUES: [
                        ("PublishTF.inputs:topicName", "tf"),
                        ("PublishTF.inputs:staticPublisher", False),
                        ("PublishTF.inputs:queueSize", 100),
                    ],
                },
            )
            
            # 5. Asignar el robot al nodo
            og.Controller.set(
                og.Controller.attribute("/World/ActionGraph/PublishTF.inputs:targetPrims"),
                [self.cfg.TARGET_PRIM_PATH]
            )
            print("[ROS2] ✅ Grafo TF creado exitosamente en /World/ActionGraph")

            # 2. (Opcional) Asignar el Parent Prim (por defecto usa World si no se pone)
            og.Controller.set(
                og.Controller.attribute("/World/ActionGraph/PublishTF.inputs:parentPrim"),
                [self.cfg.PARENT_PRIM_PATH]
            )
            
        except Exception as e:
            print(f"[ROS2] ❌ Error creando el grafo: {e}")
        

   


    def _cb_nvblox(self, msg):
        """Convierte OccupancyGrid de nvblox a tensor de observación."""
        data = np.array(msg.data, dtype=np.float32)
        # -1=desconocido→0.5, 0=libre→0.0, 100=ocupado→1.0
        data_norm = np.where(data < 0, 0.5, data / 100.0)
        
        size = self._nvblox_obs_size
        buf = np.full(size, 0.5, dtype=np.float32)  # default: desconocido
        n = min(len(data_norm), size)
        buf[:n] = data_norm[:n]
        
        with self._nvblox_lock:
            self._nvblox_obs_buf = buf
            self._nvblox_received = True

    

    def _setup_scene(self):
        # 1. Spawn manual de los objetos SOLO en la plantilla (env_0)
        self.cfg.robot_cfg.spawn.func("/World/envs/env_0/Robot", self.cfg.robot_cfg.spawn)
        self.cfg.maiz_cfg.spawn.func("/World/envs/env_0/Maiz", self.cfg.maiz_cfg.spawn,translation=[0, -0.35, 0])

        # Si tienes luces o plano de suelo, spawnéalos aquí
        sim_utils.spawn_ground_plane("/World/ground", sim_utils.GroundPlaneCfg())
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # 2. Inicializar los objetos interactivos (aún no inicializamos el sensor)
        self.robot = Articulation(self.cfg.robot_cfg)
        self.maiz = RigidObject(self.cfg.maiz_cfg)
        
        # Agregarlos al registro de la escena
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["maiz"] = self.maiz

        # 3. ¡EL PASO CLAVE! Clonamos los entornos PRIMERO
        # Esto toma env_0 y crea env_1, env_2... etc. 
        # Ahora el maiz existe físicamente en todos los entornos.
        self.scene.clone_environments(copy_from_source=False)

        # 4. AHORA INICIALIZAMOS EL SENSOR
        # Como los clones ya existen, el regex "env_.*/Maiz" encontrará todos los maíces
        # 4. AHORA INICIALIZAMOS EL SENSOR (Forma robusta usando class_type)
        self.lidar = self.cfg.sensor_cfg.class_type(self.cfg.sensor_cfg)
        self.scene.sensors["ray_caster"] = self.lidar
        
        
        
       

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """
        Procesa las acciones de la red RL [-1, 1] y las convierte en coordenadas XYZ en el cilindro.
        """
        # Guardamos las acciones originales para el buffer de skrl
        self.actions = actions.clone()

        # 1. Extraemos las dos acciones de la red (rango [-1.0, 1.0])
        # [num_envs, 2] -> action_theta y action_z
        action_theta = self.actions[:, 0]
        action_z = self.actions[:, 1]

        # 2. Mapeo Matemático al Cilindro
        # Mapeamos theta de [-1, 1] a [0, Pi] (Semicírculo frontal)
        # Cambia math.pi por (2 * math.pi) si quieres que gire el círculo completo
        theta = (action_theta + 1.0) * (math.pi / 2.0) 
        
        # Mapeamos Z de [-1, 1] a [0, height]
        z = (action_z + 1.0) * (self.cfg.height / 2.0) 

        # 3. Calculamos X e Y paramétricamente
        x = self.cfg.radius * torch.cos(theta)
        y = self.cfg.radius * torch.sin(theta)

        # 4. Juntamos todo en un tensor de posiciones objetivo [num_envs, 3]
        self.target_xyz = torch.stack([x, y, z], dim=-1)

        # Incrementamos contador de movimientos
        self.movement_count_buf += 1

        
        
    


    #5 effort joinst
    def _apply_action(self) -> None:
        """
        Mantiene el brazo en la posición target cada paso de física.
        Sin esto, los actuadores PD no tienen target y el brazo cede contra la gravedad.
        """
        self.robot.set_joint_position_target(self.target_pos)
    


    def _get_observations(self) -> dict:
        # 1. Obtener datos crudos en Coordenadas del Mundo
        hits_w = self.lidar.data.ray_hits_w 

        if self.common_step_counter == 1:
            
            env_idx = 0
            
            # Estado del sensor
            lidar_pos  = self.lidar.data.pos_w[env_idx].cpu().numpy()
            lidar_quat = self.lidar.data.quat_w[env_idx].cpu().numpy()  # wxyz
            maiz_pos   = self.maiz.data.root_pos_w[env_idx].cpu().numpy()
            
            hits = hits_w[env_idx].cpu().numpy()  # [N, 3]
            inf_mask = ~np.isfinite(hits).all(axis=1)
            valid_hits = hits[~inf_mask]
            
            print("="*50)
            print(f"LIDAR pos:  {lidar_pos}")
            print(f"LIDAR quat: {lidar_quat} (wxyz)")
            print(f"MAIZ pos:   {maiz_pos}")
            vec_to_maiz = maiz_pos - lidar_pos
            print(f"Vector lidar→maiz: {vec_to_maiz}")
            print(f"Distancia al maiz: {np.linalg.norm(vec_to_maiz):.3f} m")
            print(f"Rayos totales: {len(hits)}, Válidos: {len(valid_hits)}, Inf: {inf_mask.sum()}")
            if len(valid_hits) > 0:
                print(f"Hits válidos — media: {valid_hits.mean(axis=0)}")
            else:
                print("NO HAY HITS VÁLIDOS — lidar no apunta al maíz")
            print("="*50)

        
        # 2. Convertir a Coordenadas Locales (Centradas en el Lidar)
        lidar_pos = self.lidar.data.pos_w.unsqueeze(1) 
        lidar_local = hits_w - lidar_pos

        

        
        # 3. ¡EJECUTAR POINTNET! 
        # Devuelve las clases predichas. Tamaño: [num_envs, 13440]
        seg_results = pointnet_process(lidar_local, self.seg_model, self.device)
        self.clases_predichas = seg_results.clone()

        # Añadir temporalmente en _get_observations():
        if self.common_step_counter % 100 == 0:
            print(f"hits_w sample: {hits_w[0, :3].cpu().numpy()}")
            print(f"lidar_pos: {lidar_pos[0, 0].cpu().numpy()}")
            # ¿hits_w está en coordenadas absolutas o locales?

        # Añadir en _get_observations():
        if self.common_step_counter % 100 == 0:
            print(f"[DEBUG] lidar_pos env_0: {self.lidar.data.pos_w[0].cpu().numpy()}")
            print(f"[DEBUG] robot pos env_0: {self.robot.data.root_pos_w[0].cpu().numpy()}")
            print(f"[DEBUG] maiz pos env_0:  {self.maiz.data.root_pos_w[0].cpu().numpy()}")
            print(f"[DEBUG] env_0 origin:    {self.scene.env_origins[0].cpu().numpy()}")
            print(f"[DEBUG] rayos válidos:   {torch.isfinite(hits_w[0]).all(dim=-1).sum()}/13440")
            

        # ==========================================================
        # PUBLICAR NUBE DE PUNTOS HACIA ROS 2 (nvblox)
        # Solo se ejecuta si ROS inicializó correctamente en el __init__
        # ==========================================================
        if self._ros_enabled:
            try:
                # Obtener el timestamp UNA SOLA VEZ y usarlo en ambos
                import rclpy.time
                stamp = self._ros_node.get_clock().now().to_msg()
                self._publish_robot_base_tf(stamp)
                self._publish_plant_tf(stamp)
                self._publish_lidar_pose(stamp)
                self._publish_organized_pointcloud(hits_w, stamp)
            except Exception as e:
                print(f"[ROS2] Error publicando: {e}")

        # ==========================================================
        # --- INICIO BLOQUE VISUALIZACIÓN SEGMENTADA EN VIVO (OPEN3D) ---
        if self.common_step_counter % 100 == 0:
            env_idx = 0 
            
            # Extraemos tanto los puntos crudos como las clases predichas
            puntos_locales = lidar_local[env_idx].cpu().numpy()
            clases_predichas_np = seg_results[env_idx].cpu().numpy()

            #print(f"\n--- DEBUG POINTNET (STEP {self.common_step_counter}) ---")

            # 1. Filtrar valores infinitos para la visualización
            mascara_valida = np.isfinite(puntos_locales).all(axis=1)
            pts_filtrados = puntos_locales[mascara_valida]
            clases_filtradas = clases_predichas_np[mascara_valida]

            # 2. Filtro de distancia para limpiar la visualización
            distancias = np.linalg.norm(pts_filtrados, axis=1)
            mascara_cercanos = distancias < 5.0  
            pts_finales = pts_filtrados[mascara_cercanos]
            clases_finales = clases_filtradas[mascara_cercanos]
            
            #print(f"Puntos válidos y cercanos: {len(pts_finales)}")
            
            
            if len(pts_finales) > 0:
                #print(f"Clases únicas detectadas por PointNet: {np.unique(clases_finales)}")
                
                # CREAR NUBE PARA OPEN3D
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts_finales)
                
                # CREAR UN MAPA DE COLORES PARA LAS 11 CLASES
                colores_map = np.array([
                    [1, 0, 0],      # Clase 0: Rojo
                    [0, 1, 0],      # Clase 1: Verde
                    [0, 0, 1],      # Clase 2: Azul
                    [1, 1, 0],      # Clase 3: Amarillo
                    [1, 0, 1],      # Clase 4: Magenta
                    [0, 1, 1],      # Clase 5: Cyan
                    [0.5, 0.5, 0],  # Clase 6: Oliva
                    [0.5, 0, 0.5],  # Clase 7: Púrpura
                    [0, 0.5, 0.5],  # Clase 8: Teal
                    [0.8, 0.2, 0.5],# Clase 9: Rosa
                    [0.2, 0.8, 0.3] # Clase 10: Verde Lima
                ])
                
                # Pintar los puntos según la clase predicha
                clases_seguras = np.clip(clases_finales, 0, 10).astype(int)
                colores_puntos = colores_map[clases_seguras]
                pcd.colors = o3d.utility.Vector3dVector(colores_puntos)
                
                # >>> ABRIR VENTANA EN VIVO <<<
                #print("\n[INFO] Abriendo visor 3D de Segmentación...")
                #print("--> La simulación está pausada. Cierra la ventana de Open3D para continuar.")
                #o3d.visualization.draw_geometries([pcd], window_name=f"PointNet Segmentacion - Step {self.common_step_counter}")
            else:
                print("[INFO] No se detectaron puntos válidos en este step.")
            
            #print("--------------------------------------\n")
        # --- FIN BLOQUE VISUALIZACIÓN SEGMENTADA EN VIVO ---
        # ==========================================================

        # 4. PREPARAR OBSERVACIONES REALES PARA SKRL
        # Normalizamos las clases predichas de [0, 10] a un rango entre [0.0, 1.0]
        seg_obs_flat = (seg_results.float() / (self.cfg.num_classes - 1.0)).view(self.num_envs, -1)
        
        obs_joints = self.robot.data.joint_pos[:, self.motor_idxs]

        # En _get_observations(), después de obtener obs_joints:
        if self._ros_enabled:
            try:
                from sensor_msgs.msg import JointState
                js = JointState()
                js.header.stamp = self._ros_node.get_clock().now().to_msg()
                js.header.frame_id = ''
                js.name = self._joint_names
                # Tomar los joints del env_0 (el primero)
                joint_pos = self.robot.data.joint_pos[0, self.motor_idxs].cpu().numpy().tolist()
                # Añadir gripper si tienes su índice, o rellenar con 0
                if len(joint_pos) < 6:
                    joint_pos.append(0.0)
                js.position = joint_pos
                js.velocity = [0.0] * len(js.name)
                js.effort   = [0.0] * len(js.name)
                self._joint_state_pub.publish(js)
            except Exception as e:
                pass
        



        # joints(6) + seg_lidar(13440) + esdf_3d(8000) = 21446
        obs = torch.cat([obs_joints, seg_obs_flat], dim=-1)
        """""
        if self.common_step_counter % 500 == 0:
            import matplotlib
            matplotlib.use('Agg')  # sin display
            import matplotlib.pyplot as plt
            
            grid_3d = esdf_np.reshape(20, 20, 20)
            slice_xy = grid_3d[:, :, 10]  # slice en Z=10 (centro)
            
            plt.figure(figsize=(6, 6))
            plt.imshow(slice_xy, vmin=0, vmax=1, cmap='RdYlGn', origin='lower')
            plt.colorbar(label='ESDF (0=ocupado, 1=libre)')
            plt.title(f'ESDF 3D slice Z=10 | Step {self.common_step_counter}')
            plt.xlabel('X voxel'); plt.ylabel('Y voxel')
            plt.savefig(f'/tmp/esdf_step_{self.common_step_counter}.png', dpi=100)
            plt.close()
            print(f"[ESDF] Imagen guardada: /tmp/esdf_step_{self.common_step_counter}.png")

        """""
        
        return {"policy": obs}

    # En NbvPpoEnv — reemplazar _publish_plant_pointcloud por esto:

    def _publish_organized_pointcloud(self, hits_w, stamp=None):
        from isaaclab.utils.math import quat_rotate_inverse
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = 70
        LIDAR_WIDTH  = 192
        total        = LIDAR_HEIGHT * LIDAR_WIDTH

        lidar_pos_w = self.lidar.data.pos_w[0]
        lidar_quat_w = self.lidar.data.quat_w[0]
        pts_centered = hits_w[0] - lidar_pos_w
        pts_local = quat_rotate_inverse(lidar_quat_w, pts_centered)
        pts = pts_local.cpu().numpy().astype(np.float32)

        # Alinear frame del RayCaster Isaac Lab → frame REP-103 de nvblox
        # Isaac Lab: +Z=forward, +Y=left, -X=up
        # nvblox:    +X=forward, +Y=left, +Z=up
        pts = np.stack([pts[:, 2], pts[:, 1], -pts[:, 0]], axis=1)

        # DEBUG: Calcular ángulos de elevación para diagnóstico nvblox
        if not hasattr(self, '_debug_count'):
            self._debug_count = 0
        self._debug_count += 1
        if self._debug_count % 100 == 0:
            valid_mask_debug = np.isfinite(pts).all(axis=1)
            pts_valid = pts[valid_mask_debug]
            if len(pts_valid) > 0:
                r = np.linalg.norm(pts_valid, axis=1)
                elev_rad = np.arcsin(np.clip(pts_valid[:, 2] / r, -1.0, 1.0))
                elev_deg = np.degrees(elev_rad)
                az_rad = np.arctan2(pts_valid[:, 1], pts_valid[:, 0])
                az_deg = np.degrees(az_rad)
                print(f"\n[NVBLOX DEBUG] step={self.common_step_counter}, valid_pts={len(pts_valid)}")
                print(f"  Elevación: min={elev_deg.min():.1f}°, max={elev_deg.max():.1f}°, media={elev_deg.mean():.1f}°")
                print(f"  Azimuth:   min={az_deg.min():.1f}°, max={az_deg.max():.1f}°")
                print(f"  Distancia: min={r.min():.4f}m, max={r.max():.4f}m")
                # nvblox usa polar_angle = pi/2 - elevation
                polar_min = 90.0 - elev_deg.max()
                polar_max = 90.0 - elev_deg.min()
                print(f"  Polar angle (nvblox): min={polar_min:.1f}°, max={polar_max:.1f}°")
                print(f"  FOV nvblox espera: ±50° → elevación en [-50°, +50°]")
                if np.any(elev_deg > 50.0) or np.any(elev_deg < -50.0):
                    print(f"  ❌ Puntos FUERA del FOV nvblox!")
                else:
                    print(f"  ✓ Todos los puntos dentro del FOV nvblox")
                # Imprimir 3 puntos de ejemplo
                for i in range(min(3, len(pts_valid))):
                    print(f"  pt[{i}]: x={pts_valid[i,0]:.4f} y={pts_valid[i,1]:.4f} z={pts_valid[i,2]:.4f} dist={r[i]:.4f}")

        if pts.shape[0] < total:
            pad = np.full((total - pts.shape[0], 3), np.nan, dtype=np.float32)
            pts = np.vstack([pts, pad])
        else:
            pts = pts[:total]
        pts[~np.isfinite(pts)] = np.nan

        valid_mask = np.isfinite(pts).all(axis=1)
        valid_count = valid_mask.sum()
        if valid_count < 10:
            return

        time_col = np.zeros((total, 1), dtype=np.float32)
        pts_with_time = np.concatenate([pts, time_col], axis=1)
        pts_with_time = np.ascontiguousarray(pts_with_time)
        raw_bytes = pts_with_time.tobytes()
        msg = PointCloud2()
        msg.header.stamp     = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id  = 'gripper_link'
        msg.height           = LIDAR_HEIGHT
        msg.width            = LIDAR_WIDTH
        msg.is_dense         = False
        msg.is_bigendian     = False
        msg.fields = [
            PointField(name='x',    offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',    offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',    offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 16
        msg.row_step   = 16 * LIDAR_WIDTH
        msg.data       = raw_bytes
        self._pc_pub.publish(msg)

    def _publish_lidar_pose(self, stamp=None):
        from geometry_msgs.msg import PoseStamped
        lidar_pos  = self.lidar.data.pos_w[0]
        lidar_quat = self.lidar.data.quat_w[0]
        pose_msg = PoseStamped()
        pose_msg.header.stamp    = stamp or self._ros_node.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'world'
        pose_msg.pose.position.x = float(lidar_pos[0])
        pose_msg.pose.position.y = float(lidar_pos[1])
        pose_msg.pose.position.z = float(lidar_pos[2])
        pose_msg.pose.orientation.w = float(lidar_quat[0])
        pose_msg.pose.orientation.x = float(lidar_quat[1])
        pose_msg.pose.orientation.y = float(lidar_quat[2])
        pose_msg.pose.orientation.z = float(lidar_quat[3])
        self._pose_pub.publish(pose_msg)

        

    def _get_rewards(self) -> torch.Tensor:
        # ==========================================================
        # 1. ESCALAS DE RECOMPENSA (Idealmente moverlas a NbvPpoEnvCfg en el futuro)
        # ==========================================================
        scale_step_penalty = -0.01  # Castigo constante por cada movimiento
        scale_points_seen  = 0.001  # Recompensa por cada punto válido visto
        scale_target_class = 0.005  # Recompensa extra si el punto es de la planta
        
        # ==========================================================
        # 2. CÁLCULO DE MÓDULOS DE RECOMPENSA
        # ==========================================================
        
        # MÓDULO A: Castigo por movimiento (Efficiency penalty)
        # Empuja al robot a escanear la planta en la menor cantidad de pasos posibles
        rew_step = torch.full((self.num_envs,), scale_step_penalty, device=self.device)
        
        # MÓDULO B: Recompensa por ver puntos válidos
        # Obtenemos los rayos crudos y vemos cuáles pegaron en algo (no son infinitos)
        hits_w = self.lidar.data.ray_hits_w
        valid_hits_mask = torch.isfinite(hits_w).all(dim=-1) # Máscara Booleana [num_envs, 144]
        
        valid_points_count = valid_hits_mask.sum(dim=-1).float() # Cuántos puntos válidos por entorno
        rew_points = valid_points_count * scale_points_seen
        
        # MÓDULO C: Recompensa por ver clases específicas segmentadas
        rew_classes = torch.zeros(self.num_envs, device=self.device)
        if hasattr(self, 'clases_predichas'):
            # Supongamos que las clases 1, 2 y 3 corresponden a las hojas y el tallo del maíz
            # (Cambia estos números por los reales que usaste al entrenar PointNet)
            target_classes = [1, 2, 3] 
            
            mask_clases = torch.zeros_like(valid_hits_mask)
            for target in target_classes:
                mask_clases |= (self.clases_predichas == target)
            
            # Queremos premiar puntos que sean de la clase deseada Y que sean válidos (no rayos vacíos)
            target_points_count = (mask_clases & valid_hits_mask).sum(dim=-1).float()
            rew_classes = target_points_count * scale_target_class
            
        

        # ==========================================================
        # 3. SUMA TOTAL
        # ==========================================================
        total_reward = rew_step + rew_points + rew_classes 
        

        return total_reward

    def _reward_new_points_octree(self) -> torch.Tensor:
        """
        [MÓDULO EN CONSTRUCCIÓN]
        Aquí implementaremos la lógica del Octree para saber si los puntos 
        vistos en este step son nuevos o si ya habían sido observados.
        """
        # Por ahora retorna cero para no afectar el entrenamiento
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        
        #dones por cantidad de movimientos
        time_out = self.movement_count_buf >= self.cfg.max_movements


        died = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == 0: 
            return

        # Llama al reset de la clase padre
        super()._reset_idx(env_ids)
        
        # 1. Mover el Robot a su posición inicial (sumando el origen de su propio entorno)
        default_root = self.robot.data.default_root_state[env_ids].clone()
        default_root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(default_root[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids=env_ids)
        
        # Resetear los motores/articulaciones del robot a 0
        default_joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        default_joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)

        self.robot.set_joint_position_target(default_joint_pos, env_ids=env_ids)
        
        default_root_state_maiz = self.maiz.data.default_root_state[env_ids].clone()

        # Forzar posición absoluta: origin + offset_deseado [0, -0.35, 0]
        for i, env_id in enumerate(env_ids):
            origin = self.scene.env_origins[env_id]
            default_root_state_maiz[i, 0] = float(origin[0]) + 0.0
            default_root_state_maiz[i, 1] = float(origin[1]) + (-0.35)
            default_root_state_maiz[i, 2] = float(origin[2]) + 0.0

        self.maiz.write_root_state_to_sim(default_root_state_maiz, env_ids)

        # 3. Importante: Actualizar la memoria del objeto con el nuevo estado
        self.robot.reset(env_ids)
        self.maiz.reset(env_ids)
        self.movement_count_buf[env_ids] = 0
        #print("Entornos reseteados")
