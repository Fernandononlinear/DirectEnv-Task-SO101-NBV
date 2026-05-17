# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
from isaaclab.utils.math import quat_rotate_inverse, quat_from_euler_xyz
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
# PointNet removed — segmentation is now handled by PTv3 ROS2 node
# Semantic observations come from the SemanticOcTree GetRLE service
import open3d as o3d
import numpy as np
import threading
import isaaclab.sim.utils.prims as prim_utils
from isaacsim.core.prims import XFormPrim

from .nbv_ppo_env_cfg import NbvPpoEnvCfg


class NbvPpoEnv(DirectRLEnv):
    cfg: NbvPpoEnvCfg

    # LiDAR grid dimensions derived from cfg.
    # 360° / 0.625° = 576, pero Isaac Lab excluye el extremo superior
    # para evitar duplicar el rayo en ±180° → 575 columnas reales.
    LIDAR_HEIGHT: int = 70
    LIDAR_WIDTH: int = 575

    # Semantic octree constants (must match NUM_SEMANTICS in semantic_octomap_ros2)
    # LE format: [run_len, logodds_cls0..5, logodds_others] → 8 values
    NUM_SEMANTIC_CLASSES: int = 6   # PTv3: Soil(0), Stem(1), Leaf(2), Tassel(3), Corn(4), Pot(5)
    NUM_SEMANTIC_CHANNELS: int = 7  # NUM_SEMANTIC_CLASSES + others
    NUM_CANDIDATES: int = 100       # action_space = nbv_n_positions

    # Observation: 100 candidates × 7 semantic channels = 700
    SEMANTIC_OBS_DIM: int = NUM_CANDIDATES * NUM_SEMANTIC_CHANNELS

    # Target classes for semantic reward (PTv3 class IDs)
    TARGET_CLASSES: list = [1, 2]   # Stem=1, Leaf=2

    def __init__(self, cfg: NbvPpoEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.movement_count_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        self._plant_offset = np.array([0.0, 3.5, 0.0], dtype=np.float32)

        self._plant_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._plant_quat_w = torch.zeros((self.num_envs, 4), device=self.device)
        self._plant_pos_w[:, :] = torch.tensor(self._plant_offset, device=self.device)

        # Usar rotación inicial del config
        initial_rot = self.cfg.maiz_cfg.init_state.rot
        self._plant_initial_quat = torch.tensor(initial_rot, dtype=torch.float32, device=self.device)
        self._plant_quat_w[:, :] = self._plant_initial_quat

        print(f"El entorno se esta ejecutando en: {self.device}")

        # Semantic reward buffer — filled by _query_getrle_obs each step
        self._semantic_reward_buf = torch.zeros(self.num_envs, device=self.device)

        self._generate_cylinder_positions()

        # Solución 2: tracking de la posición INTENCIONAL del lidar
        # (evita el lag de 1 step entre XFormPrim y lidar.data.pos_w)
        self._intended_lidar_pos_w = np.tile(self.initial_position, (self.num_envs, 1))
        self._intended_lidar_quat_w = np.tile([1.0, 0.0, 0.0, 0.0], (self.num_envs, 1))

        # GetRLE proxy subprocess — initialized after ROS block
        self._getrle_proc   = None
        self._getrle_lock   = threading.Lock()
        self._getrle_available = False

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

            # GetRLE proxy subprocess (system Python 3.12 + workspace sourced)
            # Isaac Lab uses Kit Python 3.11 which cannot load Python-3.12-compiled
            # typesupport .so files alongside two Python runtimes. Using a subprocess
            # with a modified env (LD_LIBRARY_PATH includes the workspace lib dir)
            # avoids all ABI conflicts.
            try:
                import subprocess as _sp, os as _os
                _proxy_script = _os.path.join(
                    _os.path.dirname(_os.path.abspath(__file__)),
                    "getrle_proxy.py"
                )
                _ws_lib = ("/home/fondecyt/workspaces/octree/active-vision/install"
                           "/semantic_octomap_interfaces/lib")
                # Build a clean environment: start from a minimal base so
                # Isaac Lab's PYTHONPATH (numpy/3.11 kit packages) does NOT
                # leak into the system Python 3.12 subprocess.
                _proxy_env = {
                    "HOME":    _os.environ.get("HOME", ""),
                    "USER":    _os.environ.get("USER", ""),
                    "PATH":    _os.environ.get("PATH", "/usr/bin:/bin"),
                    "LANG":    _os.environ.get("LANG", "en_US.UTF-8"),
                    "ROS_DISTRO": "jazzy",
                    "ROS_VERSION": "2",
                    # ROS2 ament / DDS environment
                    "AMENT_PREFIX_PATH": _os.environ.get("AMENT_PREFIX_PATH", ""),
                    # CycloneDDS — FastDDS has a wire-format bug serializing
                    # geometry_msgs/Point[] from rclpy to rclcpp on Jazzy:
                    # origin field shifts 8 bytes earlier on deserialization.
                    # CycloneDDS handles it correctly.
                    "RMW_IMPLEMENTATION": _os.environ.get(
                        "RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"),
                    # Workspace lib dir must come FIRST so dlopen finds
                    # our typesupport .so before any system-level fallback.
                    "LD_LIBRARY_PATH": (
                        _ws_lib
                        + ":/opt/ros/jazzy/lib"
                        + ":" + _os.environ.get("LD_LIBRARY_PATH", "")
                    ),
                    # Python path: workspace site-packages only
                    "PYTHONPATH": (
                        _ws_lib + "/python3.12/site-packages"
                        + ":/opt/ros/jazzy/lib/python3.12/site-packages"
                    ),
                }
                self._getrle_proc = _sp.Popen(
                    ["/usr/bin/python3", _proxy_script],
                    stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.PIPE,
                    env=_proxy_env,
                )
                # Forward proxy stderr to console
                def _pipe_stderr(proc):
                    for line in proc.stderr:
                        print("[getrle-proxy]", line.decode(errors="replace").rstrip())
                threading.Thread(target=_pipe_stderr,
                                 args=(self._getrle_proc,), daemon=True).start()
                # Wait for "ready" signal (up to 10 s)
                import select as _sel, time as _time
                _t0 = _time.time()
                while _time.time() - _t0 < 10.0:
                    if self._getrle_proc.poll() is not None:
                        raise RuntimeError("proxy exited early")
                    _time.sleep(0.1)
                    # break early once the proxy prints "ready" to stderr
                    # (_pipe_stderr drains stderr asynchronously)
                    break   # just give it 0.1 s head-start then continue
                self._getrle_available = True
                print("[ROS2] GetRLE proxy subprocess iniciado OK")
            except Exception as e:
                print(f"[ROS2] GetRLE proxy no disponible: {e}")
                self._getrle_available = False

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

        # Quat de rotación mínima de forward → direction.
        # w = cos(θ/2), |xyz| = sin(θ/2). Antes se usaba w como magnitud de xyz,
        # lo que producía quats no normalizados (Isaac Lab los normalizaba
        # forzando una rotación equivocada → sensor apuntaba hacia abajo).
        cross_norm = np.linalg.norm(cross)
        w = np.sqrt((1 + dot) / 2)
        xyz_mag = np.sqrt(max(0.0, (1 - dot) / 2))
        xyz = cross / cross_norm * xyz_mag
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
        Publica world → lidar_frame usando lidar.data.pos_w (posición real del sensor).
        Crítico: debe coincidir con el origen real de los raycasts (hits_w se computa
        desde lidar.data.pos_w), de lo contrario nvblox integra puntos con TF incorrecto.
        """
        from geometry_msgs.msg import TransformStamped

        # Usar pos_w/quat_w real del sensor (misma fuente que hits_w)
        lidar_pos = self.lidar.data.pos_w[0].cpu().numpy()   # (x, y, z)
        lidar_quat = self.lidar.data.quat_w[0].cpu().numpy()  # (w, x, y, z)

        # DEBUG: comparar quat real vs intentado para detectar desfase de 180°
        if self.common_step_counter % 50 == 0:
            intended_q = self._intended_lidar_quat_w[0]
            intended_p = self._intended_lidar_pos_w[0]
            plant_p = self._plant_pos_w[0].cpu().numpy()
            # Vector sensor→plant esperado (en world)
            v = plant_p - lidar_pos
            v = v / (np.linalg.norm(v) + 1e-8)
            # Aplicar quat real al eje +X local para ver hacia dónde mira
            qw, qx, qy, qz = lidar_quat
            # Rotar (1,0,0) por quat: forward = q * (1,0,0) * q^-1
            fwd_x = 1 - 2*(qy*qy + qz*qz)
            fwd_y = 2*(qx*qy + qw*qz)
            fwd_z = 2*(qx*qz - qw*qy)
            fwd = np.array([fwd_x, fwd_y, fwd_z])
            print(f"[TF DBG step={self.common_step_counter}] "
                  f"pos_real={lidar_pos.round(2)} pos_intended={intended_p.round(2)} "
                  f"quat_real={lidar_quat.round(2)} quat_intended={intended_q.round(2)} "
                  f"fwd_local+X={fwd.round(2)} expected→plant={v.round(2)} "
                  f"dot={np.dot(fwd, v):+.2f}")

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id = 'world'
        tf_msg.child_frame_id = 'lidar_frame'
        tf_msg.transform.translation.x = float(lidar_pos[0])
        tf_msg.transform.translation.y = float(lidar_pos[1])
        tf_msg.transform.translation.z = float(lidar_pos[2])
        # Isaac Lab quat: (w, x, y, z) → ROS (x, y, z, w)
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
        initial_rot = self.cfg.maiz_cfg.init_state.rot  # (w, x, y, z)
        maiz_spawn_cfg.spawn.func(
            "/World/envs/env_0/Maiz", maiz_spawn_cfg.spawn,
            translation=(0.0, 3.5, 0.0),
            orientation=initial_rot,
        )

        # Formas geométricas simples para validar que nvblox genera mesh correctamente.
        # SIN rigid_props → cuerpos estáticos (no kinematic), sus posiciones las fija
        # el USD stage y no entran en el tracking kinematic de _mesh_positions_w del lidar.
        _shape_col = sim_utils.CollisionPropertiesCfg(collision_enabled=True)

        _cube_cfg = sim_utils.CuboidCfg(
            size=(0.4, 0.4, 0.6),
            collision_props=_shape_col,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        )
        _cube_cfg.func("/World/envs/env_0/TestCube", _cube_cfg, translation=(-0.8, 3.5, 0.3))

        _sphere_cfg = sim_utils.SphereCfg(
            radius=0.3,
            collision_props=_shape_col,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
        )
        _sphere_cfg.func("/World/envs/env_0/TestSphere", _sphere_cfg, translation=(0.8, 3.5, 0.3))

        _cyl_cfg = sim_utils.CylinderCfg(
            radius=0.15, height=0.7, axis="Z",
            collision_props=_shape_col,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
        )
        _cyl_cfg.func("/World/envs/env_0/TestCylinder", _cyl_cfg, translation=(0.0, 4.5, 0.35))

        prim_utils.create_prim("/World/envs/env_0/Lidar", "Xform")

        # SIN RigidBodyAPI: el sensor usará XFormPrimView (USD) como fallback.
        # Con RigidBodyAPI el sensor usaría RigidBodyView (PhysX), pero
        # set_world_poses(usd=True) solo actualiza USD, no PhysX → posición incorrecta.

        self.scene.clone_environments(copy_from_source=False)

        self.lidar = self.cfg.sensor_cfg.class_type(self.cfg.sensor_cfg)
        self.scene.sensors["ray_caster"] = self.lidar

        # Cache de XFormPrim por env. reset_xform_properties=False es obligatorio:
        # sin él el constructor limpia las propiedades de transformación del prim.
        self._lidar_xforms = [
            XFormPrim(f"/World/envs/env_{i}/Lidar", reset_xform_properties=False)
            for i in range(self.cfg.scene.num_envs)
        ]
        self._maiz_xforms = [
            XFormPrim(f"/World/envs/env_{i}/Maiz", reset_xform_properties=False)
            for i in range(self.cfg.scene.num_envs)
        ]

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

            # set_world_poses() funciona con kinematic rigid body → actualiza PhysX
            self._lidar_xforms[env_idx].set_world_poses(
                positions=torch.tensor(world_pos, dtype=torch.float32).unsqueeze(0),
                orientations=torch.tensor(quat, dtype=torch.float32).unsqueeze(0),
            )

            # Registrar posición intencional para TF correcto
            self._intended_lidar_pos_w[env_idx] = world_pos
            self._intended_lidar_quat_w[env_idx] = quat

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

        # Semantic observations via GetRLE service (semantic octree)
        obs = self._query_getrle_obs(hits_w)

        # Freq=7: primo que no divide 25 (steps/episodio) → siempre captura mid-episodio
        if self.common_step_counter % 7 == 0:
            lidar_sensor_pos = self.lidar.data.pos_w[0].cpu().numpy()
            lidar_intended_pos = self._intended_lidar_pos_w[0]
            origin_debug = self.scene.env_origins[0].cpu().numpy()
            total_rays = self.LIDAR_HEIGHT * self.LIDAR_WIDTH
            valid_rays = torch.isfinite(hits_w[0]).all(dim=-1).sum()
            ep_step = self.movement_count_buf[0].item()
            print(
                f"[DBG step={self.common_step_counter:5d} ep_step={ep_step:2d}] "
                f"sensor={lidar_sensor_pos.round(2)} "
                f"intended={lidar_intended_pos.round(2)} "
                f"valid={valid_rays}/{total_rays}"
            )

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

        return {"policy": obs}
    
    def _publish_pointcloud_world(self, hits_w, stamp=None):
        """
        Publica la nube directamente en world frame.
        SIN transformación de coordenadas — hits_w ya está en world.
        Esto elimina toda inconsistencia TF/datos.

        nvblox requiere que lidar_width sea par. El raycaster produce 575 columnas
        (impar), así que se añade 1 columna NaN al final de cada fila → 576 columnas.
        Los NaN son ignorados por nvblox (profundidad inválida).
        """
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = self.LIDAR_HEIGHT   # 70
        LIDAR_WIDTH  = self.LIDAR_WIDTH    # 575 (real raycaster columns)
        PUB_WIDTH    = LIDAR_WIDTH + 1     # 576 (even, required by nvblox Lidar model)
        total        = LIDAR_HEIGHT * LIDAR_WIDTH

        # hits_w[0] ya está en world coordinates
        pts = hits_w[0].cpu().numpy().astype(np.float32)

        if pts.shape[0] < total:
            pts = np.vstack([pts, np.full((total - pts.shape[0], 3), np.nan, dtype=np.float32)])
        else:
            pts = pts[:total]
        pts[~np.isfinite(pts)] = np.nan

        valid_count = np.isfinite(pts).all(axis=1).sum()
        if valid_count < 10:
            return

        # Debug periódico (usa pts originales antes del padding)
        if self.common_step_counter % 100 == 0:
            valid_pts = pts[np.isfinite(pts).all(axis=1)]
            if len(valid_pts) > 0:
                plant_pos = self._plant_pos_w[0].cpu().numpy()
                lidar_pos = self.lidar.data.pos_w[0].cpu().numpy()
                centroid  = valid_pts.mean(axis=0)
                print(f"\n[PC WORLD] step={self.common_step_counter}")
                print(f"  plant_pos world: {plant_pos}")
                print(f"  lidar_pos world: {lidar_pos}")
                print(f"  cloud centroid:  {centroid}")
                print(f"  dist centroid→plant: {np.linalg.norm(centroid - plant_pos):.3f}m")

        # Alineación Isaac Lab ↔ nvblox:
        #  - Azimuth: ambos usan col 0 = -π (atrás). Sin roll necesario una vez
        #    arreglado _compute_look_at_quat (antes producía quat no normalizado
        #    → sensor mal orientado → el roll compensaba accidentalmente).
        #  - Elevación: IL row 0 = -45° (abajo), nvblox row 0 = +elev_max (arriba).
        pts_2d = pts.reshape(LIDAR_HEIGHT, LIDAR_WIDTH, 3)
        pts_2d = pts_2d[::-1, :, :]                      # flip vertical (rows)
        nan_col  = np.full((LIDAR_HEIGHT, 1, 3), np.nan, dtype=np.float32)
        pts_pub  = np.ascontiguousarray(
            np.concatenate([pts_2d, nan_col], axis=1).reshape(-1, 3)
        )  # shape [70*576, 3]

        pub_total = LIDAR_HEIGHT * PUB_WIDTH
        time_col = np.zeros((pub_total, 1), dtype=np.float32)
        for row in range(LIDAR_HEIGHT):
            time_col[row * PUB_WIDTH:(row + 1) * PUB_WIDTH] = (row / (LIDAR_HEIGHT - 1)) * 0.020

        pts_with_time = np.ascontiguousarray(np.concatenate([pts_pub, time_col], axis=1))

        msg = PointCloud2()
        msg.header.stamp = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.height = LIDAR_HEIGHT
        msg.width  = PUB_WIDTH    # 576
        msg.is_dense = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name='x',    offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',    offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',    offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='time', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 16
        msg.row_step   = 16 * PUB_WIDTH
        msg.data = pts_with_time.tobytes()
        self._pc_pub.publish(msg)

    def _publish_organized_pointcloud(self, hits_w, stamp=None):
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = self.LIDAR_HEIGHT
        LIDAR_WIDTH = self.LIDAR_WIDTH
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
        LIDAR_HEIGHT = self.LIDAR_HEIGHT
        LIDAR_WIDTH = self.LIDAR_WIDTH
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

    def _query_getrle_obs(self, hits_w: torch.Tensor) -> torch.Tensor:
        """
        Query the GetRLE proxy subprocess for all envs in a single batch.

        Protocol (big-endian binary, see getrle_proxy.py):
          Send: uint32 num_envs + num_envs × 303 float32
                (origin[3] + candidates[300])
          Recv: num_envs × 700 float32 semantic histograms

        Returns (num_envs, 700) tensor; also updates _semantic_reward_buf.
        """
        import struct, numpy as _np

        zeros = torch.zeros((self.num_envs, self.SEMANTIC_OBS_DIM), device=self.device)

        if not (self._ros_enabled and self._getrle_available and self._getrle_proc is not None):
            self._semantic_reward_buf = torch.zeros(self.num_envs, device=self.device)
            return zeros

        # Build batch payload: num_envs × 303 float32 (big-endian)
        batch = _np.zeros((self.num_envs, 303), dtype='>f4')
        for e in range(self.num_envs):
            origin_w   = self.scene.env_origins[e].cpu().numpy().astype(np.float32)
            lidar_pos  = self.lidar.data.pos_w[e].cpu().numpy().astype(np.float32)
            candidates = (self.cylinder_positions + origin_w).astype(np.float32)  # (100,3)
            batch[e, :3]  = lidar_pos
            batch[e, 3:]  = candidates.flatten()

        payload = struct.pack('!I', self.num_envs) + batch.tobytes()

        # Diagnostic: on the first call confirm the batch shape & first env
        if not getattr(self, "_proxy_send_logged", False):
            print(
                f"[GetRLE→proxy] num_envs={self.num_envs} "
                f"batch.shape={batch.shape} (expect {self.num_envs} × 303) "
                f"payload_bytes={len(payload)} (expect {4 + self.num_envs*303*4}) "
                f"env0 origin={batch[0, :3].tolist()} "
                f"env0 first_cand={batch[0, 3:6].tolist()} "
                f"cylinder_positions.shape={self.cylinder_positions.shape}"
            )
            self._proxy_send_logged = True

        import time as _time
        _t0 = _time.perf_counter()

        try:
            with self._getrle_lock:
                self._getrle_proc.stdin.write(payload)
                self._getrle_proc.stdin.flush()
                expected = self.num_envs * self.SEMANTIC_OBS_DIM * 4
                raw = b''
                while len(raw) < expected:
                    chunk = self._getrle_proc.stdout.read(expected - len(raw))
                    if not chunk:
                        raise EOFError("proxy stdout closed")
                    raw += chunk
        except Exception as e:
            print(f"[GetRLE proxy] communication error: {e}")
            self._getrle_available = False
            self._semantic_reward_buf = torch.zeros(self.num_envs, device=self.device)
            return zeros

        _latency_ms = (_time.perf_counter() - _t0) * 1000.0

        # big-endian float32 → native
        hist_np = _np.frombuffer(raw, dtype='>f4').astype(np.float32)
        hist_np = hist_np.reshape(self.num_envs, self.NUM_CANDIDATES, self.NUM_SEMANTIC_CHANNELS)

        # Semantic reward: mean target-class probability across candidates
        reward_buf = torch.zeros(self.num_envs, device=self.device)
        for e in range(self.num_envs):
            sem = 0.0
            for tc in self.TARGET_CLASSES:
                if tc < self.NUM_SEMANTIC_CHANNELS:
                    sem += float(hist_np[e, :, tc].sum())
            reward_buf[e] = sem

        self._semantic_reward_buf = reward_buf
        obs_np = hist_np.reshape(self.num_envs, self.SEMANTIC_OBS_DIM)
        obs_tensor = torch.from_numpy(obs_np).to(self.device)

        # Smoke test logging: every 50 calls, report 3 of 4 metrics
        # (frecuencia del octree se ve en los logs del semantic_octomap_node).
        self._smoke_step_count = getattr(self, "_smoke_step_count", 0) + 1
        if self._smoke_step_count % 50 == 0:
            obs_sum = float(obs_tensor.abs().sum().item())
            per_channel_var = (
                obs_tensor.view(self.num_envs, self.NUM_CANDIDATES,
                                self.NUM_SEMANTIC_CHANNELS)
                .var(dim=1).mean(dim=0)
            )  # shape (7,)
            nonzero_channels = int((per_channel_var > 1e-6).sum().item())
            print(
                f"[smoke@step{self._smoke_step_count}] "
                f"obs_sum={obs_sum:.2f} latency={_latency_ms:.1f}ms "
                f"nonzero_channels={nonzero_channels}/{self.NUM_SEMANTIC_CHANNELS} "
                f"per_channel_var={per_channel_var.detach().cpu().numpy().round(4).tolist()}"
            )

        return obs_tensor

    def _get_rewards(self) -> torch.Tensor:
        scale_step_penalty = self.cfg.rew_scale_alive
        scale_points_seen  = self.cfg.rew_scale_points
        scale_target_class = self.cfg.rew_scale_classes

        rew_step = torch.full((self.num_envs,), scale_step_penalty, device=self.device)

        hits_w = self.lidar.data.ray_hits_w
        valid_hits_mask  = torch.isfinite(hits_w).all(dim=-1)
        valid_points_count = valid_hits_mask.sum(dim=-1).float()
        rew_points = valid_points_count * scale_points_seen

        # Semantic class reward from GetRLE observation (replaces PointNet clases_predichas)
        rew_classes = self._semantic_reward_buf * scale_target_class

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

        # Planta en posición fija: env_origin + offset constante.
        # No se randomiza XY/Z para que nvblox acumule scans del mismo objeto
        # en la misma posición del mundo entre episodios.
        base_plant_pos = torch.tensor(self._plant_offset, device=self.device)
        new_plant_pos = self.scene.env_origins[env_ids] + base_plant_pos

        # Orientación fija — sin randomización de yaw.
        # Con yaw aleatorio nvblox acumula TSDF de distintas orientaciones de la planta
        # en world frame → el mapa queda borroso/incompleto. La planta debe estar
        # siempre en la misma orientación para que la TSDF sea coherente entre episodios.
        new_plant_quat = self._plant_initial_quat.unsqueeze(0).repeat(len(env_ids), 1)

        if self.common_step_counter == 0:
            for i, env_idx in enumerate(env_ids):
                print(f"Env {env_idx}: pos={new_plant_pos[i].cpu().numpy()}, yaw=0.0 (fixed)")

        for i, env_idx in enumerate(env_ids):
            self._maiz_xforms[env_idx].set_world_poses(
                positions=new_plant_pos[i:i+1].cpu(),
                orientations=new_plant_quat[i:i+1].cpu(),
            )

        self._plant_pos_w[env_ids] = new_plant_pos
        self._plant_quat_w[env_ids] = new_plant_quat

        # Solo actualizar el slice del Maiz en _mesh_positions_w (shape [envs, total_meshes, 3]).
        # El Maiz es el primer entry en mesh_prim_paths → índice 0.
        # Usar broadcast a toda la dim-1 sobreescribía las posiciones de los demás meshes
        # (ground, TestCube, TestSphere, TestCylinder) con la posición de la planta.
        maiz_prim_expr = "/World/envs/env_.*/Maiz"
        n_maiz = self.lidar._num_meshes_per_env.get(maiz_prim_expr, 1)
        mesh_offset = self.lidar.mesh_offsets.get(maiz_prim_expr, None)
        if mesh_offset is not None:
            mesh_pos_offset, _ = mesh_offset
            if mesh_pos_offset.dim() == 2:
                mesh_pos_offset = mesh_pos_offset[0]
            mesh_pos_world = new_plant_pos + mesh_pos_offset.to(self.device)
        else:
            mesh_pos_world = new_plant_pos
        self.lidar._mesh_positions_w[env_ids, 0:n_maiz] = mesh_pos_world.unsqueeze(1).expand(-1, n_maiz, -1)

        init_pos = torch.tensor(self.initial_position, device=self.device) + self.scene.env_origins[env_ids]

        for i, env_idx in enumerate(env_ids):
            direction = -(init_pos[i].cpu().numpy() - self._plant_pos_w[env_idx].cpu().numpy())
            quat = self._compute_look_at_quat(direction)

            self._lidar_xforms[env_idx].set_world_poses(
                positions=init_pos[i:i+1].cpu(),
                orientations=torch.tensor(quat, dtype=torch.float32).unsqueeze(0),
            )

            # Actualizar posición intencional en reset
            self._intended_lidar_pos_w[env_idx] = init_pos[i].cpu().numpy()
            self._intended_lidar_quat_w[env_idx] = quat

        self.movement_count_buf[env_ids] = 0
