# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
from isaaclab.utils.math import quat_rotate_inverse, quat_from_euler_xyz
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from .Proceso_lidar_poinnet import pointnet_process
from .pointnet import PointNetSegHead
import open3d as o3d
import numpy as np
import threading
import isaaclab.sim.utils.prims as prim_utils
from isaacsim.core.prims import XFormPrim

from .nbv_ppo_env_cfg import NbvPpoEnvCfg


class NbvPpoEnv(DirectRLEnv):
    cfg: NbvPpoEnvCfg

    def __init__(self, cfg: NbvPpoEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.movement_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self._plant_offset = np.array([0.0, 3.5, 0.0], dtype=np.float32)

        self._plant_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._plant_quat_w = torch.zeros((self.num_envs, 4), device=self.device)
        self._plant_pos_w[:, :] = torch.tensor(self._plant_offset, device=self.device)
        self._plant_quat_w[:, :] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        print(f"El entorno se esta ejecutando en: {self.device}")
        self.seg_model = PointNetSegHead(
            num_points=self.cfg.num_points_lidar,
            m=self.cfg.num_classes
        ).to(self.device)

        try:
            path_pesos = "/home/fondecyt/NBV/NBV_PPO/source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/best_model.pth"
            self.seg_model.load_state_dict(
                torch.load(path_pesos, map_location=self.device, weights_only=False)
            )
            print("EXITO! Pesos de PointNet cargados correctamente.")
        except Exception as e:
            print(f"ERROR cargando pesos: {e}")

        self._generate_cylinder_positions()

        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
        manager.set_extension_enabled_immediate("omni.graph.action", True)

        self._ros_enabled = False
        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import PointCloud2, PointField
            from geometry_msgs.msg import PoseStamped, TransformStamped
            from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
            from rosgraph_msgs.msg import Clock

            try:
                if not rclpy.ok():
                    rclpy.init()
            except Exception:
                pass

            self._ros_node = rclpy.create_node('isaac_lab_nbv_publisher')

            qos_sensor = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1
            )

            self._clock_pub = self._ros_node.create_publisher(Clock, '/clock', 10)
            self._pose_pub = self._ros_node.create_publisher(PoseStamped, '/nbv/pose_lidar', qos_sensor)
            self._pc_pub = self._ros_node.create_publisher(PointCloud2, '/nbv/plant_pointcloud', qos_sensor)
            self._pc_fixed_pub = self._ros_node.create_publisher(PointCloud2, '/nbv/plant_pointcloud_fixed', qos_sensor)
            print("[ROS2] Publisher para /clock creado")
            print("[ROS2] Publisher para /nbv/pose_lidar creado")
            print("[ROS2] Publisher para /nbv/plant_pointcloud creado")
            print("[ROS2] Publisher para /nbv/plant_pointcloud_fixed creado")

            self._tf_broadcaster = TransformBroadcaster(self._ros_node)
            self._static_tf_broadcaster = StaticTransformBroadcaster(self._ros_node)
            self._plant_tf_published = False
            print("[ROS2] StaticTransformBroadcaster para plant_frame creado")

            self._ros_thread = threading.Thread(
                target=rclpy.spin,
                args=(self._ros_node,),
                daemon=True
            )
            self._ros_thread.start()

            self._ros_enabled = True
            print("[ROS2] Nodo ROS2 inicializado correctamente (JAZZY)")

        except Exception as e:
            print(f"[ROS2] ROS2 no disponible, continuando sin bridge: {e}")
            self._ros_enabled = False

    def _generate_cylinder_positions(self):
        n = self.cfg.nbv_n_positions
        theta = np.random.uniform(0, 2 * np.pi, n)
        z = np.random.uniform(0, self.cfg.nbv_cylinder_height, n)

        self._plant_offset = np.array([0.0, 3.5, 0.0], dtype=np.float32)

        self.cylinder_positions = np.zeros((n, 3), dtype=np.float32)
        self.cylinder_positions[:, 0] = self.cfg.nbv_cylinder_radius * np.cos(theta) + self._plant_offset[0]
        self.cylinder_positions[:, 1] = self.cfg.nbv_cylinder_radius * np.sin(theta) + self._plant_offset[1]
        self.cylinder_positions[:, 2] = z + self._plant_offset[2]

        self.initial_position = np.array([
            self.cfg.nbv_cylinder_radius + self._plant_offset[0],
            self._plant_offset[1],
            self.cfg.nbv_cylinder_height / 2.0 + self._plant_offset[2]
        ], dtype=np.float32)

        self._current_position_idx = 0

    def _compute_look_at_quat(self, direction):
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        forward = np.array([1.0, 0.0, 0.0])
        cross = np.cross(forward, direction)
        dot = float(np.dot(forward, direction))

        if np.linalg.norm(cross) < 1e-6:
            if dot > 0:
                return np.array([1.0, 0.0, 0.0, 0.0])
            else:
                return np.array([0.0, 0.0, 1.0, 0.0])

        cross_norm = np.linalg.norm(cross)
        w = np.sqrt((1 + dot) * 2) / 2
        xyz = cross / cross_norm * w
        return np.array([w, xyz[0], xyz[1], xyz[2]])

    def _publish_robot_base_tf(self, stamp=None):
        from geometry_msgs.msg import TransformStamped
        origin = self.scene.env_origins[0].cpu().numpy()
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id = 'base_link'
        tf_msg.transform.translation.x = float(origin[0])
        tf_msg.transform.translation.y = float(origin[1])
        tf_msg.transform.translation.z = float(origin[2])
        tf_msg.transform.rotation.w = 1.0
        self._tf_broadcaster.sendTransform(tf_msg)

    def _publish_lidar_tf(self, stamp=None):
        from geometry_msgs.msg import TransformStamped
        origin = self.scene.env_origins[0].cpu().numpy()
        pos = self.cylinder_positions[self._current_position_idx]
        world_pos = pos + origin
        direction = -pos
        random_offset = np.random.uniform(-0.05, 0.05, size=3)
        direction = direction + random_offset
        quat = self._compute_look_at_quat(direction)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'base_link'
        tf_msg.child_frame_id = 'lidar_frame'
        tf_msg.transform.translation.x = float(world_pos[0] - origin[0])
        tf_msg.transform.translation.y = float(world_pos[1] - origin[1])
        tf_msg.transform.translation.z = float(world_pos[2] - origin[2])
        tf_msg.transform.rotation.w = float(quat[0])
        tf_msg.transform.rotation.x = float(quat[1])
        tf_msg.transform.rotation.y = float(quat[2])
        tf_msg.transform.rotation.z = float(quat[3])
        self._tf_broadcaster.sendTransform(tf_msg)

    def _publish_lidar_tf_real(self, stamp=None):
        """
        Publica world → lidar_frame usando la posición y orientación 
        REALES del lidar (lidar.data.pos_w y lidar.data.quat_w).
        """
        from geometry_msgs.msg import TransformStamped
        
        lidar_pos = self.lidar.data.pos_w[0].cpu().numpy()
        lidar_quat = self.lidar.data.quat_w[0].cpu().numpy()  # (w, x, y, z)
        
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id = 'lidar_frame'
        tf_msg.transform.translation.x = float(lidar_pos[0])
        tf_msg.transform.translation.y = float(lidar_pos[1])
        tf_msg.transform.translation.z = float(lidar_pos[2])
        # Isaac Lab (w,x,y,z) → ROS (x,y,z,w)
        tf_msg.transform.rotation.x = float(lidar_quat[1])
        tf_msg.transform.rotation.y = float(lidar_quat[2])
        tf_msg.transform.rotation.z = float(lidar_quat[3])
        tf_msg.transform.rotation.w = float(lidar_quat[0])
        self._tf_broadcaster.sendTransform(tf_msg)

    def _publish_plant_tf_dynamic(self, stamp=None):
        """
        Publica world → plant_frame con la posición REAL actual de la planta.
        DEBE ser dinámico (no static) porque la planta se mueve en cada reset.
        """
        from geometry_msgs.msg import TransformStamped
        
        # Usar la posición real del env_0 (la que se usa para visualizar)
        plant_pos = self._plant_pos_w[0].cpu().numpy()
        
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id = 'plant_frame'
        tf_msg.transform.translation.x = float(plant_pos[0])
        tf_msg.transform.translation.y = float(plant_pos[1])
        tf_msg.transform.translation.z = float(plant_pos[2])
        tf_msg.transform.rotation.w = 1.0
        self._tf_broadcaster.sendTransform(tf_msg)  # broadcaster DINÁMICO, no static

    def _setup_scene(self):
        sim_utils.spawn_ground_plane("/World/ground", sim_utils.GroundPlaneCfg())
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        import copy
        maiz_spawn_cfg = copy.deepcopy(self.cfg.maiz_cfg)
        maiz_spawn_cfg.prim_path = "/World/envs/env_0/Maiz"
        maiz_spawn_cfg.spawn.func("/World/envs/env_0/Maiz", maiz_spawn_cfg.spawn, translation=(0.0, 3.5, 0.0))

        prim_utils.create_prim("/World/envs/env_0/Lidar", "Xform")

        self.scene.clone_environments(copy_from_source=False)

        self.lidar = self.cfg.sensor_cfg.class_type(self.cfg.sensor_cfg)
        self.scene.sensors["ray_caster"] = self.lidar

        marker_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/NBV_Markers",
            markers={
                "cylinder_pos": sim_utils.SphereCfg(
                    radius=0.02,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                ),
                "lidar_pos": sim_utils.ConeCfg(
                    radius=0.05,
                    height=0.1,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                ),
                "plant_pos": sim_utils.SphereCfg(
                    radius=0.05,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
                ),
            }
        )
        self.debug_markers = VisualizationMarkers(marker_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        self.movement_count_buf += 1

    def _apply_action(self) -> None:
        idx = torch.argmax(self.actions, dim=-1)

        for env_idx in range(self.num_envs):
            pos_idx = idx[env_idx].item()
            pos = self.cylinder_positions[pos_idx].copy()

            origin = self.scene.env_origins[env_idx].cpu().numpy()
            world_pos = pos + origin

            maiz_pos = self._plant_pos_w[env_idx].cpu().numpy()
            direction = maiz_pos - world_pos

            random_offset = np.random.uniform(-0.05, 0.05, size=3)
            target_with_offset = maiz_pos + random_offset
            direction = target_with_offset - world_pos

            quat = self._compute_look_at_quat(direction)

            XFormPrim(
                f"/World/envs/env_{env_idx}/Lidar",
                positions=torch.tensor(world_pos, dtype=torch.float32, device=self.device).unsqueeze(0),
                orientations=torch.tensor(quat, dtype=torch.float32, device=self.device).unsqueeze(0)
            )

            self._current_position_idx = pos_idx

    def _get_observations(self) -> dict:
        hits_w = self.lidar.data.ray_hits_w

        if self.common_step_counter == 1:
            env_idx = 0
            lidar_pos = self.lidar.data.pos_w[env_idx].cpu().numpy()
            lidar_quat = self.lidar.data.quat_w[env_idx].cpu().numpy()
            maiz_pos = self._plant_pos_w[env_idx].cpu().numpy()

            hits = hits_w[env_idx].cpu().numpy()
            inf_mask = ~np.isfinite(hits).all(axis=1)
            valid_hits = hits[~inf_mask]

            print("=" * 50)
            print(f"LIDAR pos:  {lidar_pos}")
            print(f"LIDAR quat: {lidar_quat} (wxyz)")
            print(f"MAIZ pos:   {maiz_pos}")
            vec_to_maiz = maiz_pos - lidar_pos
            print(f"Vector lidar->maiz: {vec_to_maiz}")
            print(f"Distancia al maiz: {np.linalg.norm(vec_to_maiz):.3f} m")
            print(f"Rayos totales: {len(hits)}, Validos: {len(valid_hits)}, Inf: {inf_mask.sum()}")
            if len(valid_hits) > 0:
                print(f"Hits validos -- media: {valid_hits.mean(axis=0)}")
            else:
                print("NO HAY HITS VALIDOS -- lidar no apunta al maiz")
            print("=" * 50)

        lidar_pos = self.lidar.data.pos_w.unsqueeze(1)
        lidar_local = hits_w - lidar_pos

        # Process PointNet in batches to avoid OOM
        batch_size = 2
        all_seg_results = []
        for i in range(0, self.num_envs, batch_size):
            end_idx = min(i + batch_size, self.num_envs)
            batch = lidar_local[i:end_idx]
            
            # Normalize batch
            min_val = batch.min(dim=1, keepdim=True)[0]
            max_val = batch.max(dim=1, keepdim=True)[0]
            denom = max_val - min_val
            denom[denom == 0] = 1.0
            points_norm = (batch - min_val) / denom
            points_norm = points_norm.transpose(2, 1).to(self.device)
            
            with torch.no_grad():
                logits, _, _ = self.seg_model(points_norm)
                seg_labels = torch.argmax(logits, dim=2)
                all_seg_results.append(seg_labels)
        
        seg_results = torch.cat(all_seg_results, dim=0)
        self.clases_predichas = seg_results.clone()

        if self.common_step_counter % 100 == 0:
            print(f"hits_w sample: {hits_w[0, :3].cpu().numpy()}")
            print(f"lidar_pos: {lidar_pos[0, 0].cpu().numpy()}")
            print(f"[DEBUG] lidar_pos env_0: {self.lidar.data.pos_w[0].cpu().numpy()}")
            origin_debug = self.scene.env_origins[0].cpu().numpy()
            print(f"[DEBUG] maiz pos env_0:  {self._plant_pos_w[0].cpu().numpy()}")
            print(f"[DEBUG] env_0 origin:    {origin_debug}")
            print(f"[DEBUG] rayos validos:   {torch.isfinite(hits_w[0]).all(dim=-1).sum()}/13440")

        if self._ros_enabled:
            try:
                import rclpy.time
                stamp = self._ros_node.get_clock().now().to_msg()
                self._publish_world_tf(stamp)           # world existe como raíz
                self._publish_plant_tf_dynamic(stamp)   # world → plant_frame (dinámico)
                self._publish_lidar_tf_real(stamp)      # world → lidar_frame (real)
                self._publish_lidar_pose(stamp)
                self._publish_pointcloud_world(hits_w, stamp)   # en world frame
                self._publish_cylinder_markers(stamp)
            except Exception as e:
                print(f"[ROS2] Error publicando: {e}")

        origin = self.scene.env_origins[0].cpu().numpy()
        cylinder_positions_world = self.cylinder_positions + origin
        
        all_lidar_pos = []
        all_plant_pos = []
        for env_idx in range(self.num_envs):
            all_lidar_pos.append(self.lidar.data.pos_w[env_idx].cpu().numpy())
            all_plant_pos.append(self._plant_pos_w[env_idx].cpu().numpy())
        
        marker_positions = np.vstack([
            cylinder_positions_world,
            np.array(all_lidar_pos),
            np.array(all_plant_pos)
        ])
        marker_indices = np.zeros(len(marker_positions), dtype=int)
        marker_indices[:-2] = 0
        marker_indices[-2] = 1
        marker_indices[-1] = 2

        self.debug_markers.visualize(translations=marker_positions, marker_indices=marker_indices)

        if self.common_step_counter % 100 == 0:
            env_idx = 0
            puntos_locales = lidar_local[env_idx].cpu().numpy()
            clases_predichas_np = seg_results[env_idx].cpu().numpy()

            mascara_valida = np.isfinite(puntos_locales).all(axis=1)
            pts_filtrados = puntos_locales[mascara_valida]
            clases_filtradas = clases_predichas_np[mascara_valida]

            distancias = np.linalg.norm(pts_filtrados, axis=1)
            mascara_cercanos = distancias < 5.0
            pts_finales = pts_filtrados[mascara_cercanos]
            clases_finales = clases_filtradas[mascara_cercanos]

            if len(pts_finales) > 0:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts_finales)

                colores_map = np.array([
                    [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
                    [0, 1, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
                    [0.8, 0.2, 0.5], [0.2, 0.8, 0.3]
                ])

                clases_seguras = np.clip(clases_finales, 0, 10).astype(int)
                colores_puntos = colores_map[clases_seguras]
                pcd.colors = o3d.utility.Vector3dVector(colores_puntos)
            else:
                print("[INFO] No se detectaron puntos validos en este step.")

        seg_obs_flat = (seg_results.float() / (self.cfg.num_classes - 1.0)).view(self.num_envs, -1)

        obs = seg_obs_flat

        return {"policy": obs}
    
    def _publish_pointcloud_world(self, hits_w, stamp=None):
        """
        Publica la nube directamente en world frame.
        SIN transformación de coordenadas — hits_w ya está en world.
        Esto elimina toda inconsistencia TF/datos.
        """
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = 70
        LIDAR_WIDTH = 192
        total = LIDAR_HEIGHT * LIDAR_WIDTH

        # hits_w[0] ya está en world coordinates — no transformar
        pts = hits_w[0].cpu().numpy().astype(np.float32)

        if pts.shape[0] < total:
            pad = np.full((total - pts.shape[0], 3), np.nan, dtype=np.float32)
            pts = np.vstack([pts, pad])
        else:
            pts = pts[:total]
        pts[~np.isfinite(pts)] = np.nan

        valid_count = np.isfinite(pts).all(axis=1).sum()
        if valid_count < 10:
            return

        # Debug periódico
        if self.common_step_counter % 100 == 0:
            valid_pts = pts[np.isfinite(pts).all(axis=1)]
            if len(valid_pts) > 0:
                plant_pos = self._plant_pos_w[0].cpu().numpy()
                lidar_pos = self.lidar.data.pos_w[0].cpu().numpy()
                centroid = valid_pts.mean(axis=0)
                print(f"\n[PC WORLD] step={self.common_step_counter}")
                print(f"  plant_pos world: {plant_pos}")
                print(f"  lidar_pos world: {lidar_pos}")
                print(f"  cloud centroid:  {centroid}")
                print(f"  dist centroid→plant: {np.linalg.norm(centroid - plant_pos):.3f}m")

        time_col = np.zeros((total, 1), dtype=np.float32)
        for row in range(LIDAR_HEIGHT):
            time_col[row * LIDAR_WIDTH:(row + 1) * LIDAR_WIDTH] = (row / (LIDAR_HEIGHT - 1)) * 0.020

        pts_with_time = np.ascontiguousarray(np.concatenate([pts, time_col], axis=1))

        msg = PointCloud2()
        msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'world'   # ← publicar en world, no en lidar_frame
        msg.height = LIDAR_HEIGHT
        msg.width = LIDAR_WIDTH
        msg.is_dense = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name='x', offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 16
        msg.row_step = 16 * LIDAR_WIDTH
        msg.data = pts_with_time.tobytes()
        self._pc_pub.publish(msg)

    def _publish_organized_pointcloud(self, hits_w, stamp=None):
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = 70
        LIDAR_WIDTH = 192
        total = LIDAR_HEIGHT * LIDAR_WIDTH

        lidar_pos_w = self.lidar.data.pos_w[0]
        lidar_quat_w = self.lidar.data.quat_w[0]
        pts_centered = hits_w[0] - lidar_pos_w
        pts_local = quat_rotate_inverse(lidar_quat_w, pts_centered)
        pts = pts_local.cpu().numpy().astype(np.float32)

        pts = np.stack([pts[:, 2], pts[:, 1], -pts[:, 0]], axis=1)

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
                print(f"  Elevacion: min={elev_deg.min():.1f}, max={elev_deg.max():.1f}, media={elev_deg.mean():.1f}")
                print(f"  Azimuth:   min={az_deg.min():.1f}, max={az_deg.max():.1f}")
                print(f"  Distancia: min={r.min():.4f}m, max={r.max():.4f}m")
                print(f"  FOV nvblox espera: +/-50 -> elevacion en [-50, +50]")
                if np.any(elev_deg > 50.0) or np.any(elev_deg < -50.0):
                    print(f"  Puntos FUERA del FOV nvblox!")
                else:
                    print(f"  Todos los puntos dentro del FOV nvblox")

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

        # Time field: incremental per row (0 to 20ms) so nvblox scan_duration > 0
        time_col = np.zeros((total, 1), dtype=np.float32)
        for row in range(LIDAR_HEIGHT):
            start = row * LIDAR_WIDTH
            end = start + LIDAR_WIDTH
            time_col[start:end] = (row / (LIDAR_HEIGHT - 1)) * 0.020
        pts_with_time = np.concatenate([pts, time_col], axis=1)
        pts_with_time = np.ascontiguousarray(pts_with_time)
        raw_bytes = pts_with_time.tobytes()

        msg = PointCloud2()
        msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'lidar_frame'
        msg.height = LIDAR_HEIGHT
        msg.width = LIDAR_WIDTH
        msg.is_dense = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 16
        msg.row_step = 16 * LIDAR_WIDTH
        msg.data = raw_bytes
        self._pc_pub.publish(msg)

    def _publish_world_tf(self, stamp=None):
        """Publica world como raíz absoluta (identidad)"""
        from geometry_msgs.msg import TransformStamped
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id = 'world_anchor'  # dummy para que world exista
        tf_msg.transform.rotation.w = 1.0
        # No es necesario publicar world en sí, pero sí asegurarse
        # de que plant_frame y lidar_frame son hijos directos de world

    def _publish_fixed_pointcloud(self, hits_w, stamp=None):
        """Publica nube en world frame (fija respecto al suelo) para visualización"""
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = 70
        LIDAR_WIDTH = 192
        total = LIDAR_HEIGHT * LIDAR_WIDTH

        # hits_w ya está en world frame
        pts = hits_w[0].cpu().numpy().astype(np.float32)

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

        # Time field simple para visualización
        time_col = np.full((total, 1), 0.001, dtype=np.float32)
        pts_with_time = np.concatenate([pts, time_col], axis=1)
        pts_with_time = np.ascontiguousarray(pts_with_time)
        raw_bytes = pts_with_time.tobytes()

        msg = PointCloud2()
        msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.height = LIDAR_HEIGHT
        msg.width = LIDAR_WIDTH
        msg.is_dense = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 16
        msg.row_step = 16 * LIDAR_WIDTH
        msg.data = raw_bytes
        self._pc_fixed_pub.publish(msg)

    def _publish_lidar_pose(self, stamp=None):
        from geometry_msgs.msg import PoseStamped
        lidar_pos = self.lidar.data.pos_w[0]
        lidar_quat = self.lidar.data.quat_w[0]
        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'world'
        pose_msg.pose.position.x = float(lidar_pos[0])
        pose_msg.pose.position.y = float(lidar_pos[1])
        pose_msg.pose.position.z = float(lidar_pos[2])
        pose_msg.pose.orientation.w = float(lidar_quat[0])
        pose_msg.pose.orientation.x = float(lidar_quat[1])
        pose_msg.pose.orientation.y = float(lidar_quat[2])
        pose_msg.pose.orientation.z = float(lidar_quat[3])
        self._pose_pub.publish(pose_msg)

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
            marker.lifetime = Duration(sec=30)  # Persistir 30 segundos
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

    def _get_rewards(self) -> torch.Tensor:
        scale_step_penalty = self.cfg.rew_scale_alive
        scale_points_seen = self.cfg.rew_scale_points
        scale_target_class = self.cfg.rew_scale_classes

        rew_step = torch.full((self.num_envs,), scale_step_penalty, device=self.device)

        hits_w = self.lidar.data.ray_hits_w
        valid_hits_mask = torch.isfinite(hits_w).all(dim=-1)
        valid_points_count = valid_hits_mask.sum(dim=-1).float()
        rew_points = valid_points_count * scale_points_seen

        rew_classes = torch.zeros(self.num_envs, device=self.device)
        if hasattr(self, 'clases_predichas'):
            target_classes = [1, 2, 3]
            mask_clases = torch.zeros_like(valid_hits_mask)
            for target in target_classes:
                mask_clases |= (self.clases_predichas == target)
            target_points_count = (mask_clases & valid_hits_mask).sum(dim=-1).float()
            rew_classes = target_points_count * scale_target_class

        total_reward = rew_step + rew_points + rew_classes
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.movement_count_buf >= self.cfg.max_movements
        died = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == 0:
            return

        super()._reset_idx(env_ids)

        rand_radius = 1.0
        rand_height = 0.5
        rand_yaw_range = np.pi

        theta = torch.rand(len(env_ids), device=self.device) * 2 * np.pi
        r = torch.rand(len(env_ids), device=self.device) * rand_radius
        dz = (torch.rand(len(env_ids), device=self.device) - 0.5) * rand_height

        rand_offset = torch.zeros((len(env_ids), 3), device=self.device)
        rand_offset[:, 0] = r * torch.cos(theta)
        rand_offset[:, 1] = r * torch.sin(theta)
        rand_offset[:, 2] = dz

        base_plant_pos = torch.tensor(self._plant_offset, device=self.device)
        new_plant_pos = self.scene.env_origins[env_ids] + base_plant_pos + rand_offset

        yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * rand_yaw_range
        new_plant_quat = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)

        if self.common_step_counter == 0:
            for i, env_idx in enumerate(env_ids):
                print(f"Env {env_idx}: pos={new_plant_pos[i].cpu().numpy()}, yaw={yaw[i].item():.3f}")

        for i, env_idx in enumerate(env_ids):
            XFormPrim(
                f"/World/envs/env_{env_idx}/Maiz",
                positions=new_plant_pos[i:i+1],
                orientations=new_plant_quat[i:i+1]
            )

        self._plant_pos_w[env_ids] = new_plant_pos
        self._plant_quat_w[env_ids] = new_plant_quat

        mesh_offset = self.lidar.mesh_offsets.get("/World/envs/env_.*/Maiz/.*", None)
        if mesh_offset is not None:
            mesh_pos_offset, mesh_ori_offset = mesh_offset
            if mesh_pos_offset.dim() == 2:
                mesh_pos_offset = mesh_pos_offset[0]
                mesh_ori_offset = mesh_ori_offset[0]
            mesh_pos_world = new_plant_pos + mesh_pos_offset.to(self.device)
            self.lidar._mesh_positions_w[env_ids] = mesh_pos_world.unsqueeze(1)
        else:
            self.lidar._mesh_positions_w[env_ids] = new_plant_pos.unsqueeze(1)

        init_pos = torch.tensor(self.initial_position, device=self.device) + self.scene.env_origins[env_ids]
        
        for i, env_idx in enumerate(env_ids):
            direction = -(init_pos[i].cpu().numpy() - self._plant_pos_w[env_idx].cpu().numpy())
            quat = self._compute_look_at_quat(direction)
            
            XFormPrim(
                f"/World/envs/env_{env_idx}/Lidar",
                positions=init_pos[i:i+1],
                orientations=torch.tensor(quat, dtype=torch.float32, device=self.device).unsqueeze(0)
            )

        self.movement_count_buf[env_ids] = 0
