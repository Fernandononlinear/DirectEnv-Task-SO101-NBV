# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import torch
from collections.abc import Sequence
from collections import deque

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
from isaaclab.sensors import Camera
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


# ── PLY helpers (usados por _save_best_episode) ────────────────────────────── #

def _write_ply_xyz(points: np.ndarray, path: str) -> None:
    """PLY binario XYZ sin atributos adicionales."""
    pts = np.asarray(points, dtype=np.float32)
    with open(path, "wb") as f:
        f.write((
            f"ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(pts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n"
        ).encode())
        f.write(pts.tobytes())


def _write_ply_with_scalar(points: np.ndarray, scalars: np.ndarray, path: str) -> None:
    """PLY ASCII con propiedad escalar visit_order para colorizar en MeshLab."""
    pts = np.asarray(points, dtype=np.float32)
    with open(path, "w") as f:
        f.write(
            f"ply\nformat ascii 1.0\n"
            f"element vertex {len(pts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float visit_order\n"
            "end_header\n"
        )
        for p, s in zip(pts, scalars):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {float(s):.0f}\n")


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
    NUM_CANDIDATES: int = 432       # action_space = nbv_n_positions (v2: 36×12)

    # Observation: 432 candidates × 7 semantic channels = 3024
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


        # Semantic reward buffer — filled by _query_getrle_obs each step
        self._semantic_reward_buf = torch.zeros(self.num_envs, device=self.device)

        self._generate_cylinder_positions()

        # ── Ground-truth coverage tracking (point cloud, estándar de literatura) ─
        self._load_gt_cloud()
        # Bool mask: qué puntos del GT cloud han sido cubiertos este episodio
        if self.cfg.use_domain_randomization:
            self._gt_covered: list[np.ndarray] = [
                np.zeros(self._gt_ns[i], dtype=bool) for i in range(self.num_envs)
            ]
        else:
            self._gt_covered: list[np.ndarray] = [
                np.zeros(self._gt_n, dtype=bool) for _ in range(self.num_envs)
            ]
        # Nube reconstruida acumulada (para precision)
        self._rec_cloud: list[np.ndarray] = [
            np.empty((0, 3), dtype=np.float32) for _ in range(self.num_envs)
        ]
        self._prev_recall      = np.zeros(self.num_envs, dtype=np.float32)
        self._success_awarded  = np.zeros(self.num_envs, dtype=bool)

        # Per-env episode-level metric accumulators
        self._ep_ig_sum   = np.zeros(self.num_envs, dtype=np.float32)  # cumulative Δcoverage
        self._ep_zero_ig  = np.zeros(self.num_envs, dtype=np.int32)    # steps with Δ≈0
        self._ep_steps    = np.zeros(self.num_envs, dtype=np.int32)    # steps this episode
        self._views_to_80 = np.full(self.num_envs, -1, dtype=np.int32) # step when coverage≥0.80
        self._views_to_90 = np.full(self.num_envs, -1, dtype=np.int32) # step when coverage≥0.90

        # Milestone tracking (bonus único por hito por episodio)
        self._milestone_awarded: list[np.ndarray] = [
            np.zeros(len(self.cfg.milestone_thresholds), dtype=bool)
            for _ in range(self.num_envs)
        ]

        # Octree uncertainty tracking (from GetRLE channel 6 = "others")
        self._last_obs_hist  = np.zeros((self.num_envs, self.NUM_CANDIDATES, self.NUM_SEMANTIC_CHANNELS),
                                        dtype=np.float32)
        self._prev_frontier  = np.zeros(self.num_envs, dtype=np.float32)

        # Ring buffers for episode-level metrics (logged as running mean)
        _buf = lambda: deque(maxlen=200)
        self._mbuf_coverage = _buf()  # coverage_at_termination
        self._mbuf_views80  = _buf()  # views_to_80
        self._mbuf_views90  = _buf()  # views_to_90
        self._mbuf_ep_steps = _buf()  # episode length in steps
        # Métricas de vista TEMPRANA (es donde NBV>random según Burusa 2024;
        # en el régimen saturado random ya empata, ver project_lidar_sim_real_mismatch)
        self._mbuf_cov1 = _buf()      # coverage tras la 1ª vista
        self._mbuf_cov3 = _buf()      # coverage tras la 3ª vista
        self._mbuf_cov5 = _buf()      # coverage tras la 5ª vista
        self._mbuf_auc  = _buf()      # AUC de la curva coverage-vs-vistas (normalizada)

        # Solución 2: tracking de la posición INTENCIONAL del lidar
        # (evita el lag de 1 step entre XFormPrim y lidar.data.pos_w)
        self._intended_lidar_pos_w = np.tile(self.initial_position, (self.num_envs, 1))
        self._intended_lidar_quat_w = np.tile([1.0, 0.0, 0.0, 0.0], (self.num_envs, 1))

        # ── Best-episode recording ─────────────────────────────────────────── #
        self._ep_step_clouds: list[list] = [[] for _ in range(self.num_envs)]
        self._ep_pos_indices: list[list] = [[] for _ in range(self.num_envs)]
        # Curva de coverage por vista (para coverage@k y AUC de vista temprana)
        self._ep_cov_curve:   list[list] = [[] for _ in range(self.num_envs)]
        self._all_cov_curves: list[dict] = []   # persiste curvas de episodios completados para dump post-eval
        self._visited_positions: list[set] = [set() for _ in range(self.num_envs)]
        self._best_episode_cov: float = -1.0
        _ep_root = self.cfg.log_dir if self.cfg.log_dir else "logs/best_episodes"
        self._best_ep_dir: str = os.path.join(_ep_root, "best_episodes")
        os.makedirs(self._best_ep_dir, exist_ok=True)

        # Mejor episodio por eficiencia: menos pasos para alcanzar 80% cobertura
        self._best_views80: int = 10**9
        self._best_views80_dir: str = os.path.join(_ep_root, "best_views80_episodes")
        os.makedirs(self._best_views80_dir, exist_ok=True)

        # GetRLE proxy subprocess — initialized after ROS block
        self._getrle_proc   = None
        self._getrle_lock   = threading.Lock()
        self._getrle_available = False

        # Per-env point cloud accumulation buffers (world-frame XYZ, float32)
        self._cloud_buffers = [np.empty((0, 3), dtype=np.float32)
                               for _ in range(self.num_envs)]

        # Semantic segmentation proxy (conda pointcept Python, inference only)
        self._seg_proc      = None
        self._seg_lock      = threading.Lock()
        self._seg_available = False

        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
        manager.set_extension_enabled_immediate("omni.graph.action", True)

        self._ros_enabled = False
        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import PointCloud2, PointField, Image
            from geometry_msgs.msg import PoseStamped, TransformStamped
            from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
            from rosgraph_msgs.msg import Clock

            try:
                import os as _os2
                _os2.environ.setdefault("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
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
            self._cam_img_pub   = self._ros_node.create_publisher(Image, '/nbv/camera/image_raw', qos_sensor)
            self._cam_debug_pub = self._ros_node.create_publisher(Image, '/nbv/camera/debug',     qos_sensor)
            # Per-env semantic publishers: /nbv/semantic_pointcloud_0, _1, ...
            self._semantic_pubs = [
                self._ros_node.create_publisher(
                    PointCloud2, f'/nbv/semantic_pointcloud_{e}', qos_sensor)
                for e in range(self.num_envs)
            ]
            # Alias for env 0 used by legacy RViz config
            self._semantic_pub = self._semantic_pubs[0]

            self._tf_broadcaster = TransformBroadcaster(self._ros_node)
            self._static_tf_broadcaster = StaticTransformBroadcaster(self._ros_node)
            self._plant_tf_published = False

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
                _octree_ws = _os.environ.get(
                    "NBV_OCTREE_WS",
                    _os.path.expanduser("~/workspaces/octree/active-vision"),
                )
                _ws_lib = _os.path.join(
                    _octree_ws, "install", "semantic_octomap_interfaces", "lib"
                )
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
                    ["/usr/bin/python3", _proxy_script, str(self.num_envs)],
                    stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.PIPE,
                    env=_proxy_env,
                )
                # Forward proxy stderr to console; signal when "ready" appears
                _getrle_ready = threading.Event()
                def _pipe_stderr(proc):
                    for line in proc.stderr:
                        msg = line.decode(errors="replace").rstrip()
                        print("[getrle-proxy]", msg)
                        if "ready" in msg:
                            _getrle_ready.set()
                threading.Thread(target=_pipe_stderr,
                                 args=(self._getrle_proc,), daemon=True).start()
                # Wait up to 45 s for proxy to signal ready.
                # The proxy itself waits up to 30 s for /semantic_octomap/query_rle.
                import time as _time
                print("[ROS2] Esperando GetRLE proxy (semantic_octomap_node debe estar corriendo)...")
                if not _getrle_ready.wait(timeout=45.0):
                    if self._getrle_proc.poll() is not None:
                        raise RuntimeError("proxy exited before ready")
                    print("[ROS2] GetRLE proxy: sin señal ready en 45s, continuando de todas formas")
                self._getrle_available = True
                print("[ROS2] GetRLE proxy subprocess iniciado OK")
            except Exception as e:
                print(f"[ROS2] GetRLE proxy no disponible: {e}")
                self._getrle_available = False

            # ── Semantic segmentation proxy (conda pointcept, Python 3.8) ──
            try:
                _seg_script = _os.path.join(
                    _os.path.dirname(_os.path.abspath(__file__)),
                    "semantic_seg_proxy.py"
                )
                _conda_prefix = _os.environ.get(
                    "NBV_POINTCEPT_ENV",
                    _os.path.expanduser("~/anaconda3/envs/pointcept"),
                )
                _conda_python = _os.path.join(_conda_prefix, "bin", "python")
                # Minimal env: NO ROS2, NO Isaac paths — just conda pointcept
                _seg_env = {
                    "HOME":  _os.environ.get("HOME", ""),
                    "USER":  _os.environ.get("USER", ""),
                    "PATH":  f"{_conda_prefix}/bin:/usr/bin:/bin",
                    "LANG":  _os.environ.get("LANG", "en_US.UTF-8"),
                    "CONDA_PREFIX": _conda_prefix,
                }
                self._seg_proc = _sp.Popen(
                    [_conda_python, _seg_script],
                    stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.PIPE,
                    env=_seg_env,
                )
                def _pipe_seg_stderr(proc):
                    for line in proc.stderr:
                        print("[seg-proxy]", line.decode(errors="replace").rstrip())
                threading.Thread(target=_pipe_seg_stderr,
                                 args=(self._seg_proc,), daemon=True).start()
                # Give model time to load (~5 s for PTv3)
                import time as _time2
                _time2.sleep(6.0)
                if self._seg_proc.poll() is not None:
                    raise RuntimeError("seg proxy exited during load")
                self._seg_available = True
                print("[SEG] Semantic segmentation proxy iniciado OK")
            except Exception as e:
                print(f"[SEG] Proxy no disponible: {e}")
                self._seg_available = False

            self._ros_thread = threading.Thread(
                target=rclpy.spin,
                args=(self._ros_node,),
                daemon=True
            )
            self._ros_thread.start()

            self._ros_enabled = True

        except Exception as e:
            print(f"[ROS2] ROS2 no disponible, continuando sin bridge: {e}")
            self._ros_enabled = False

    def _generate_cylinder_positions(self):
        n = self.cfg.nbv_n_positions
        self._plant_offset = np.array([0.0, 3.5, 0.0], dtype=np.float32)

        # Uniform grid on the cylinder: n_theta × n_z = n.
        # n_z comes from config (nbv_n_heights); n_theta fills the rest.
        n_z     = self.cfg.nbv_n_heights
        n_theta = int(np.ceil(n / n_z))
        arc = float(getattr(self.cfg, "nbv_cylinder_arc", 2 * np.pi))
        if arc >= 2 * np.pi - 1e-6:
            # Cilindro completo (comportamiento histórico): sin duplicar 0/2π.
            thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        else:
            # Semicilindro (despliegue): arco parcial centrado en +x (dirección
            # planta→brazo), extremos incluidos. Con arc=π → 180° frontales.
            thetas = np.linspace(-arc / 2.0, arc / 2.0, n_theta, endpoint=True)
        zs     = np.linspace(self.cfg.nbv_cylinder_zmin, self.cfg.nbv_cylinder_height, n_z)

        pairs = np.array([[t, z] for t in thetas for z in zs], dtype=np.float32)
        # Trim or pad to exactly n candidates
        if len(pairs) > n:
            pairs = pairs[:n]
        elif len(pairs) < n:
            extra = pairs[np.random.choice(len(pairs), n - len(pairs), replace=True)]
            pairs = np.vstack([pairs, extra])

        theta_arr = pairs[:, 0]
        z_arr     = pairs[:, 1]

        self.cylinder_positions = np.zeros((n, 3), dtype=np.float32)
        self.cylinder_positions[:, 0] = self.cfg.nbv_cylinder_radius * np.cos(theta_arr) + self._plant_offset[0]
        self.cylinder_positions[:, 1] = self.cfg.nbv_cylinder_radius * np.sin(theta_arr) + self._plant_offset[1]
        self.cylinder_positions[:, 2] = z_arr + self._plant_offset[2]

        print(f"[NBV] Cylinder grid: {n_theta} angles × {n_z} heights = {len(pairs)} candidates")

        self.initial_position = np.array([
            self.cfg.nbv_cylinder_radius + self._plant_offset[0],
            self._plant_offset[1],
            self.cfg.nbv_cylinder_height / 2.0 + self._plant_offset[2]
        ], dtype=np.float32)

        self._current_position_idx = np.zeros(self.num_envs, dtype=int)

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
        pos = self.cylinder_positions[self._current_position_idx[0]]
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
        sim_utils.spawn_ground_plane("/World/ground", sim_utils.GroundPlaneCfg(color=(0.0, 0.0, 0.0)))
        # Visual soil layer on top of the physics ground plane
        soil_cfg = sim_utils.MeshCuboidCfg(
            size=(100.0, 100.0, 0.01),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(139/255, 90/255, 43/255),
                roughness=0.9,
                metallic=0.0,
            ),
        )
        soil_cfg.func("/World/ground_visual", soil_cfg, translation=(0.0, 0.0, -0.005))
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

        prim_utils.create_prim("/World/envs/env_0/Lidar", "Xform")

        # ── Domain Randomization: pre-spawn 100 plantas en posiciones de parking ── #
        # Las plantas se teletransportan al reset; sólo la activa queda en el área NBV.
        # IMPORTANTE: deben spawnearse ANTES de clone_environments y de self.lidar = ...
        # para que el raycaster incluya sus meshes en _initialize_warp_meshes().
        if self.cfg.use_domain_randomization:
            self._dr_n_plants    = 100
            self._dr_park_x_base = 1000.0   # primera planta en x=1000m
            self._dr_park_spacing = 5.0      # separación entre plantas en parking
            self._dr_xforms: list[XFormPrim] = []
            self._dr_active_plant_idx = np.zeros(self.num_envs, dtype=np.int32)

            # USD del dataset son Z-up (Blender default) → identidad, sin rotación 90°X
            _dr_quat = (1.0, 0.0, 0.0, 0.0)
            self._dr_plant_quat = _dr_quat  # guardado para _reset_idx

            for i in range(self._dr_n_plants):
                plant_spawn = copy.deepcopy(self.cfg.maiz_cfg.spawn)
                plant_spawn.usd_path = os.path.join(
                    self.cfg.dataset_path, f"maize_{i+1:04d}.usd"
                )
                prim_path = f"/World/DR_Plants/plant_{i+1:04d}"
                park_pos  = (
                    self._dr_park_x_base + i * self._dr_park_spacing,
                    0.0, 0.0,
                )
                plant_spawn.func(prim_path, plant_spawn,
                                 translation=park_pos, orientation=_dr_quat)
                self._dr_xforms.append(
                    XFormPrim(prim_path, reset_xform_properties=False)
                )
            print(f"[DR] Pre-spawneadas {self._dr_n_plants} plantas en /World/DR_Plants/")

        # SIN RigidBodyAPI: el sensor usará XFormPrimView (USD) como fallback.
        # Con RigidBodyAPI el sensor usaría RigidBodyView (PhysX), pero
        # set_world_poses(usd=True) solo actualiza USD, no PhysX → posición incorrecta.

        self.scene.clone_environments(copy_from_source=False)

        # En DR: reemplazar mesh_prim_paths con los 100 paths globales ANTES de
        # construir el raycaster (los paths se leen una sola vez en _initialize_warp_meshes).
        if self.cfg.use_domain_randomization:
            self.cfg.sensor_cfg.mesh_prim_paths = [
                f"/World/DR_Plants/plant_{i+1:04d}"
                for i in range(self._dr_n_plants)
            ]

        self.lidar = self.cfg.sensor_cfg.class_type(self.cfg.sensor_cfg)
        self.scene.sensors["ray_caster"] = self.lidar

        # En DR: las posiciones iniciales en _mesh_positions_w corresponden a los
        # parkings (raycaster las leyó del stage). Nada que hacer aquí.

        # RGB camera — spawned by CameraCfg with env_.* pattern after cloning.
        # T_cam_lidar = identity: same position/orientation as LiDAR (world convention).
        self.camera = Camera(self.cfg.camera_cfg)
        self.scene.sensors["camera"] = self.camera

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

        # En DR: parquear la planta original lejos para que no se superponga con las DR
        if self.cfg.use_domain_randomization:
            _park = torch.tensor([[-500.0, 0.0, 0.0]], dtype=torch.float32)
            _id_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
            for xf in self._maiz_xforms:
                xf.set_world_poses(positions=_park, orientations=_id_q)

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
        # DDQN y Categórico PPOv9:  actions shape=(num_envs, 1)   → squeeze al índice
        #   (skrl DQN/DDQN retorna argmax(Q, dim=1, keepdim=True); CategoricalMixin
        #    retorna sample().unsqueeze(-1) → ambos (num_envs, 1)).
        # Continuo Gaussiano PPO:   actions shape=(num_envs, 432) → argmax del vector.
        # dim()==1 (num_envs,) es un caso defensivo por si el wrapper hace squeeze.
        # NOTA: antes del commit 301bfbe faltaba la rama (num_envs,1) → el DDQN caía
        # en el argmax de un eje de tamaño 1 y elegía SIEMPRE el índice 0 (bug).
        if self.actions.dim() == 1:
            idx = self.actions.long()
        elif self.actions.shape[-1] == 1:
            idx = self.actions.long().squeeze(-1)
        else:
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

            pos_t = torch.tensor(world_pos, dtype=torch.float32).unsqueeze(0)
            quat_t = torch.tensor(quat, dtype=torch.float32).unsqueeze(0)

            self._lidar_xforms[env_idx].set_world_poses(positions=pos_t, orientations=quat_t)

            # Camera tracks LiDAR exactly (T_cam_lidar = identity).
            # convention="world" matches _compute_look_at_quat (+X forward).
            self.camera.set_world_poses(
                positions=pos_t.to(self.device),
                orientations=quat_t.to(self.device),
                env_ids=[env_idx],
                convention="world",
            )

            # Registrar posición intencional para TF correcto
            self._intended_lidar_pos_w[env_idx] = world_pos
            self._intended_lidar_quat_w[env_idx] = quat

            self._current_position_idx[env_idx] = pos_idx

    def _get_observations(self) -> dict:
        hits_w = self.lidar.data.ray_hits_w

        # Semantic observations via GetRLE service (semantic octree)
        obs = self._query_getrle_obs(hits_w)

        if self._ros_enabled:
            try:
                import rclpy.time
                stamp = self._ros_node.get_clock().now().to_msg()
                self._publish_world_tf(stamp)           # world existe como raíz
                self._publish_plant_tf_dynamic(stamp)   # world → plant_frame (dinámico)
                self._publish_lidar_tf_real(stamp)      # world → lidar_frame (real)
                self._publish_lidar_pose(stamp)
                self._publish_pointcloud_world(hits_w, stamp)   # XYZRGB en world frame (per-view)
                self._publish_camera_image(stamp)               # imagen RGB de cámara
                self._publish_cylinder_markers(stamp)
                self._accumulate_and_segment(hits_w, stamp)     # nube acumulada + segmentación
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

        # ── Acumular cobertura GT (point cloud, KDTree) ───────────────────────
        # GT cloud está en el frame de env 0. Para envs 1-N, los hits están
        # desplazados por env_origins[i]. Restamos ese desplazamiento para
        # llevar los hits al mismo frame que el GT antes de comparar.
        # GT cloud está en frame local (env_origin=[0,0,0] al generarse).
        # Para comparar, convertir hits de world → local restando env_origin[i].
        _use_dr = self.cfg.use_domain_randomization
        for env_idx in range(self.num_envs):
            _n = self._gt_ns[env_idx] if _use_dr else self._gt_n
            if _n == 0:
                continue
            pts   = hits_w[env_idx].cpu().numpy().astype(np.float32)
            valid = np.isfinite(pts).all(axis=1)
            new_pts = pts[valid]
            if len(new_pts) > 0:
                env_origin = self.scene.env_origins[env_idx].cpu().numpy()
                new_pts_local = (new_pts - env_origin).astype(np.float32)

                self._ep_step_clouds[env_idx].append(new_pts.copy())

                _tree = self._gt_trees[env_idx] if _use_dr else self._gt_tree
                for idx_list in _tree.query_ball_point(
                        new_pts_local, r=self.cfg.coverage_delta):
                    if idx_list:
                        self._gt_covered[env_idx][idx_list] = True
                buf = self._rec_cloud[env_idx]
                if len(buf) < 5000:
                    self._rec_cloud[env_idx] = np.vstack([buf, new_pts_local])

        # Visited mask: 432 binary floats (1 = already visited this episode)
        visited_mask = np.zeros((self.num_envs, self.NUM_CANDIDATES), dtype=np.float32)
        for env_idx in range(self.num_envs):
            for idx in self._visited_positions[env_idx]:
                visited_mask[env_idx, idx] = 1.0
        visited_t = torch.tensor(visited_mask, device=self.device, dtype=torch.float32)
        obs = torch.cat([obs, visited_t], dim=-1)

        return {"policy": obs}
    
    def _project_lidar_to_rgb(self, hits_w: torch.Tensor, env_idx: int = 0):
        """
        Project world LiDAR hits onto the RGB camera image.

        Uses the LiDAR intended pose (always current) instead of camera.data.pos_w
        (which lags by one camera update period and shows the env origin until
        the first camera buffer refresh).

        World camera convention (forward=+X, left=+Y, up=+Z):
            depth  → X_cam > 0
            right  → -Y_cam   ⟹  u = fx * (-Y/X) + cx
            down   → -Z_cam   ⟹  v = fy * (-Z/X) + cy

        Returns:
            colors    (N, 3) uint8  — per-point RGB, zeros for uncolored points
            debug_img (H, W, 3) uint8 — camera image with LiDAR dots + crosshair
        """
        N = hits_w.shape[1]
        colors = np.zeros((N, 3), dtype=np.uint8)

        if self.camera.data.output is None or "rgb" not in self.camera.data.output:
            return colors, None
        rgb_raw = self.camera.data.output["rgb"]
        if rgb_raw is None:
            return colors, None

        rgb_img = (rgb_raw[env_idx] if rgb_raw.ndim == 4 else rgb_raw).cpu().numpy()[:, :, :3].copy()

        # ── depth map for occlusion filtering ─────────────────────────────────
        depth_map = None
        depth_key = "distance_to_image_plane"
        if depth_key in self.camera.data.output and self.camera.data.output[depth_key] is not None:
            d_raw = self.camera.data.output[depth_key]
            depth_map = (d_raw[env_idx] if d_raw.ndim >= 4 else d_raw).cpu().numpy().squeeze()
        H, W = rgb_img.shape[:2]

        # ── camera pose from LiDAR (always current, T_cam_lidar = identity) ──
        cam_pos = self._intended_lidar_pos_w[env_idx]          # (3,) float32
        quat_w  = self._intended_lidar_quat_w[env_idx]         # (w,x,y,z) world conv

        # ── intrinsics: prefer camera buffer, fall back to config values ──────
        K_data = self.camera.data.intrinsic_matrices
        if K_data is not None and K_data[env_idx].abs().sum() > 0:
            K = K_data[env_idx].cpu().numpy()
        else:
            fl = self.cfg.camera_cfg.spawn.focal_length
            ha = self.cfg.camera_cfg.spawn.horizontal_aperture
            fx_k = fl * W / ha
            K = np.array([[fx_k, 0, W/2.0], [0, fx_k, H/2.0], [0, 0, 1.0]])
        fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]

        # ── rotation matrix from world-convention quat (R: cam→world) ─────────
        qw, qx, qy, qz = quat_w
        R = np.array([
            [1-2*(qy*qy+qz*qz),   2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)],
            [  2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz),   2*(qy*qz-qw*qx)],
            [  2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)],
        ])

        pts          = hits_w[env_idx].cpu().numpy()
        valid_finite = np.isfinite(pts).all(axis=1)
        debug_img    = rgb_img.copy()

        if valid_finite.any():
            pts_cam  = (pts[valid_finite] - cam_pos) @ R   # world → cam_world
            in_front = pts_cam[:, 0] > 0.01                # X > 0

            if in_front.any():
                pc  = pts_cam[in_front]
                # world convention: right=-Y, down=-Z, forward=+X
                lidar_depth = pc[:, 0]                          # depth along optical axis
                u_f = fx * (-pc[:, 1]) / lidar_depth + cx
                v_f = fy * (-pc[:, 2]) / lidar_depth + cy
                u_i = u_f.astype(int)
                v_i = v_f.astype(int)
                in_frame = (u_i >= 0) & (u_i < W) & (v_i >= 0) & (v_i < H)

                # depth test: reject points occluded by closer geometry
                # distance_to_image_plane = X_cam for world-convention camera
                if depth_map is not None:
                    cam_depth_at_px = depth_map[v_i[in_frame], u_i[in_frame]]  # (K,)
                    depth_tol = 0.15  # 15 cm tolerance
                    depth_ok  = np.abs(lidar_depth[in_frame] - cam_depth_at_px) < depth_tol
                else:
                    depth_ok  = np.ones(int(in_frame.sum()), dtype=bool)

                finite_idx   = np.where(valid_finite)[0]
                in_front_idx = np.where(in_front)[0]
                frame_idx    = np.where(in_frame)[0]
                valid_frame  = frame_idx[depth_ok]

                global_idx = finite_idx[in_front_idx[valid_frame]]
                colors[global_idx] = rgb_img[v_i[valid_frame], u_i[valid_frame]]

                # cyan dots on debug image (only depth-validated points)
                for ui, vi in zip(u_i[valid_frame], v_i[valid_frame]):
                    debug_img[max(0,vi-2):min(H,vi+3), max(0,ui-2):min(W,ui+3)] = [0, 255, 255]

        # ── magenta crosshair at plant center ─────────────────────────────────
        plant_w   = self._plant_pos_w[env_idx].cpu().numpy()
        plant_cam = (plant_w - cam_pos) @ R
        if plant_cam[0] > 0.01:
            u_p = int(fx * (-plant_cam[1]) / plant_cam[0] + cx)
            v_p = int(fy * (-plant_cam[2]) / plant_cam[0] + cy)
            if 0 <= u_p < W and 0 <= v_p < H:
                sz = 12
                debug_img[max(0,v_p-sz):min(H,v_p+sz+1), max(0,u_p-1):min(W,u_p+2)] = [255, 0, 255]
                debug_img[max(0,v_p-1):min(H,v_p+2), max(0,u_p-sz):min(W,u_p+sz+1)] = [255, 0, 255]

        return colors, debug_img

    def _publish_pointcloud_world(self, hits_w, stamp=None):
        """
        Publica nube XYZRGB en world frame en /nbv/plant_pointcloud.

        RGB se obtiene proyectando cada punto LiDAR sobre la cámara RGB co-localizada.
        El campo `rgb` usa el formato PCL packed (uint32 0x00RRGGBB cast a float32).
        Los puntos NaN (sin retorno LiDAR) se incluyen con rgb=0 para mantener la
        estructura organizada height×width que esperan los nodos de segmentación.
        """
        from sensor_msgs.msg import PointCloud2, PointField
        LIDAR_HEIGHT = self.LIDAR_HEIGHT   # 70
        LIDAR_WIDTH  = self.LIDAR_WIDTH    # 575

        total = LIDAR_HEIGHT * LIDAR_WIDTH
        pts = hits_w[0].cpu().numpy().astype(np.float32)

        if pts.shape[0] < total:
            pts = np.vstack([pts, np.full((total - pts.shape[0], 3), np.nan, dtype=np.float32)])
        else:
            pts = pts[:total]
        pts[~np.isfinite(pts)] = np.nan

        valid_count = np.isfinite(pts).all(axis=1).sum()
        if valid_count < 10:
            return

        # Get per-point RGB from camera projection + debug overlay image
        colors_u8, debug_img = self._project_lidar_to_rgb(hits_w, env_idx=0)
        if debug_img is not None and hasattr(self, '_cam_debug_pub'):
            self._publish_image_msg(debug_img, 'lidar_frame', self._cam_debug_pub, stamp)

        # Pack RGB as PCL uint32 (0x00RRGGBB) stored as float32 bits
        rgb_u32 = (
            (colors_u8[:, 0].astype(np.uint32) << 16) |
            (colors_u8[:, 1].astype(np.uint32) << 8)  |
             colors_u8[:, 2].astype(np.uint32)
        )
        rgb_f32 = rgb_u32.view(np.float32)  # reinterpret bits, no conversion
        # Fix shape: padear rgb a 'total' para igualar el padding de pts (rgb=0 en puntos sin retorno LiDAR)
        if rgb_f32.shape[0] < total:
            rgb_f32 = np.concatenate([rgb_f32, np.zeros(total - rgb_f32.shape[0], dtype=np.float32)])
        else:
            rgb_f32 = rgb_f32[:total]

        dt = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32),
                       ('rgb', np.float32)])
        arr = np.zeros(total, dtype=dt)
        arr['x']   = pts[:, 0]
        arr['y']   = pts[:, 1]
        arr['z']   = pts[:, 2]
        arr['rgb'] = rgb_f32

        msg = PointCloud2()
        msg.header.stamp   = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.height  = LIDAR_HEIGHT
        msg.width   = LIDAR_WIDTH
        msg.is_dense     = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name='x',   offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',   offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',   offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 16
        msg.row_step   = 16 * LIDAR_WIDTH
        msg.data       = arr.tobytes()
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

    def _publish_image_msg(self, img_rgb: np.ndarray, frame_id: str, publisher, stamp=None):
        """Publish a (H,W,3) uint8 numpy array as sensor_msgs/Image rgb8."""
        from sensor_msgs.msg import Image as ImageMsg
        H, W   = img_rgb.shape[:2]
        msg    = ImageMsg()
        msg.header.stamp    = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.height    = H
        msg.width     = W
        msg.encoding  = 'rgb8'
        msg.is_bigendian = False
        msg.step      = 3 * W
        msg.data      = img_rgb.astype(np.uint8).tobytes()
        publisher.publish(msg)

    def _publish_camera_image(self, stamp=None):
        """Publica la imagen RGB de la cámara env_0 en /nbv/camera/image_raw."""
        if self.camera.data.output is None or "rgb" not in self.camera.data.output:
            return
        rgb_raw = self.camera.data.output["rgb"]
        if rgb_raw is None:
            return
        img_np  = (rgb_raw[0] if rgb_raw.ndim == 4 else rgb_raw).cpu().numpy()
        img_rgb = img_np[:, :, :3]
        self._publish_image_msg(img_rgb, 'lidar_frame', self._cam_img_pub, stamp)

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
            current_pos = self.cylinder_positions[self._current_position_idx[0]] + origin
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

    def _reset_octree(self, env_ids: list[int] | None = None) -> None:
        """Send a reset message (0x01) to the getrle proxy.

        The proxy calls reset_octomap on ALL its octree clients. With num_envs>1,
        only the envs in env_ids actually need resetting, but since each env has its
        own independent octree node and the proxy resets them all in parallel, the
        overhead is negligible and correctness is guaranteed.
        """
        import struct as _struct
        if not (self._ros_enabled and self._getrle_available and self._getrle_proc is not None):
            return
        try:
            with self._getrle_lock:
                self._getrle_proc.stdin.write(_struct.pack('B', 0x01))
                self._getrle_proc.stdin.flush()
                ack = self._getrle_proc.stdout.read(1)
                if not ack or ack[0] != 0x01:
                    print("[GetRLE proxy] reset_octomap ack not received")
        except Exception as e:
            print(f"[GetRLE proxy] reset_octomap error: {e}")
            self._getrle_available = False

    def _query_getrle_obs(self, hits_w: torch.Tensor) -> torch.Tensor:
        """
        Query the GetRLE proxy subprocess for all envs in a single batch.

        Protocol (big-endian binary, see getrle_proxy.py):
          Send: uint32 num_envs + num_envs × 1083 float32
                (origin[3] + candidates[1080])
          Recv: num_envs × 2520 float32 semantic histograms

        Returns (num_envs, 2520) tensor; also updates _semantic_reward_buf.
        """
        import struct, numpy as _np

        zeros = torch.zeros((self.num_envs, self.SEMANTIC_OBS_DIM), device=self.device)

        if not (self._ros_enabled and self._getrle_available and self._getrle_proc is not None):
            self._semantic_reward_buf = torch.zeros(self.num_envs, device=self.device)
            return zeros

        # Build batch payload: num_envs × (3 + NUM_CANDIDATES×3) float32 (big-endian)
        n_floats = 3 + self.NUM_CANDIDATES * 3
        batch = _np.zeros((self.num_envs, n_floats), dtype='>f4')
        for e in range(self.num_envs):
            origin_w   = self.scene.env_origins[e].cpu().numpy().astype(np.float32)
            lidar_pos  = self.lidar.data.pos_w[e].cpu().numpy().astype(np.float32)
            candidates = (self.cylinder_positions + origin_w).astype(np.float32)
            batch[e, :3]  = lidar_pos
            batch[e, 3:]  = candidates.flatten()

        # Protocol v2: 1-byte type prefix (0x00=query, 0x01=reset) + 4B num_envs + data
        payload = struct.pack('B', 0x00) + struct.pack('!I', self.num_envs) + batch.tobytes()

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
        # Guardar histograma para métricas de octree (frontier_ratio, etc.)
        self._last_obs_hist[:] = hist_np
        obs_np = hist_np.reshape(self.num_envs, self.SEMANTIC_OBS_DIM)
        obs_tensor = torch.from_numpy(obs_np).to(self.device)

        # Smoke test logging: every 50 calls, report 3 of 4 metrics
        # (frecuencia del octree se ve en los logs del semantic_octomap_node).
        return obs_tensor

    # ── Semantic accumulation + segmentation ─────────────────────────────── #

    def _voxelize(self, coord: np.ndarray, grid: float = 0.01) -> np.ndarray:
        """Average-pool coordinates inside each voxel cell."""
        vox  = np.floor(coord / grid).astype(np.int64)
        keys = vox[:, 0] * 10**12 + vox[:, 1] * 10**6 + vox[:, 2]
        _, inv = np.unique(keys, return_inverse=True)
        n = inv.max() + 1
        out = np.zeros((n, 3), dtype=np.float32)
        np.add.at(out, inv, coord)
        counts = np.bincount(inv, minlength=n).astype(np.float32)
        return out / counts[:, None]

    def _accumulate_and_segment(self, hits_w: torch.Tensor, stamp=None) -> None:
        """
        Para cada env: acumula hits LiDAR en buffer voxelizado, ejecuta PTv3
        y publica en /nbv/semantic_pointcloud_{env_idx} → cada octree se
        actualiza con datos de su propio env.
        """
        import struct as _struct
        for env_idx in range(self.num_envs):
            pts   = hits_w[env_idx].cpu().numpy().astype(np.float32)
            valid = np.isfinite(pts).all(axis=1)
            new_pts = pts[valid]
            if len(new_pts) == 0:
                continue

            buf = self._cloud_buffers[env_idx]
            merged = np.vstack([buf, new_pts]) if len(buf) > 0 else new_pts
            self._cloud_buffers[env_idx] = self._voxelize(merged, grid=0.01)
            buf = self._cloud_buffers[env_idx]

            N = len(buf)
            if N < 50 or not self._seg_available or self._seg_proc is None:
                continue

            payload = _struct.pack('!I', N) + buf.astype('>f4').tobytes()
            try:
                with self._seg_lock:
                    self._seg_proc.stdin.write(payload)
                    self._seg_proc.stdin.flush()
                    expected = N * 4
                    raw = b''
                    while len(raw) < expected:
                        chunk = self._seg_proc.stdout.read(expected - len(raw))
                        if not chunk:
                            raise EOFError('seg proxy stdout cerrado')
                        raw += chunk
                labels_4 = np.frombuffer(raw, dtype='>i4').astype(np.int32)
            except Exception as e:
                print(f"[SEG] Error comunicación proxy env={env_idx}: {e}")
                self._seg_available = False
                return

            self._publish_semantic_cloud(buf, labels_4, stamp, env_idx=env_idx)

    def _publish_semantic_cloud(self, coord: np.ndarray, labels_4cls: np.ndarray,
                                stamp=None, env_idx: int = 0) -> None:
        """
        Publica la nube acumulada segmentada en /nbv/semantic_pointcloud.

        Remapeo de clases (nuestro 4-class → 6-class del octree):
          0 Stem  → 1   [  0, 128,   0]
          1 Leaf  → 2   [  0, 255,   0]
          2 Tassel→ 3   [128,  64,   0]
          3 Corn  → 4   [255, 165,   0]
        """
        from sensor_msgs.msg import PointCloud2, PointField

        # Remap 4-class → 6-class
        REMAP_4_TO_6 = np.array([1, 2, 3, 4], dtype=np.int32)
        labels_6 = REMAP_4_TO_6[np.clip(labels_4cls, 0, 3)]

        # Class colors matching ptv3_node.py CLASS_COLORS (6-class palette)
        CLASS_COLORS = np.array([
            [255, 215,   0],   # 0 Soil   (unused)
            [  0, 128,   0],   # 1 Stem
            [  0, 255,   0],   # 2 Leaf
            [128,  64,   0],   # 3 Tassel
            [255, 165,   0],   # 4 Corn
            [128,   0, 128],   # 5 Pot    (unused)
        ], dtype=np.uint32)

        rgb_u32 = (
            (CLASS_COLORS[labels_6, 0] << 16) |
            (CLASS_COLORS[labels_6, 1] <<  8) |
             CLASS_COLORS[labels_6, 2]
        ).astype(np.uint32)
        rgb_f32 = rgb_u32.view(np.float32)

        N  = len(coord)
        dt = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32),
                       ('rgb', np.float32), ('semantic_color', np.float32)])
        arr = np.zeros(N, dtype=dt)
        arr['x']              = coord[:, 0]
        arr['y']              = coord[:, 1]
        arr['z']              = coord[:, 2]
        arr['rgb']            = rgb_f32
        arr['semantic_color'] = rgb_f32   # same bits, read by octomap for class extraction

        msg = PointCloud2()
        msg.header.stamp    = stamp or self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.height    = 1
        msg.width     = N
        msg.is_dense     = True
        msg.is_bigendian = False
        msg.fields = [
            PointField(name='x',              offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',              offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',              offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb',            offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name='semantic_color', offset=16, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 20
        msg.row_step   = 20 * N
        msg.data       = arr.tobytes()
        self._semantic_pubs[env_idx].publish(msg)

    # ─────────────────────────────────────────────────────────────────────── #

    def _load_gt_cloud(self):
        """Carga el GT point cloud y construye KDTree para cobertura O(N log M)."""
        from scipy.spatial import KDTree

        if self.cfg.use_domain_randomization:
            # ── DR: precargar los 100 GT clouds del dataset ──────────────── #
            # GT del dataset: frame Z-up local (Z=altura 0-3m).
            # Transform a world frame: pts_world = pts_local + plant_offset
            # (solo traslación; los GT ya están en Z-up, igual que el frame sim).
            print("[DR] Precargando 100 GT clouds del dataset...")
            self._dr_gt_clouds: list[np.ndarray] = []
            missing = 0
            for i in range(self._dr_n_plants):
                gt_path = os.path.join(
                    self.cfg.dataset_path, f"maize_{i+1:04d}_gt.npy"
                )
                if not os.path.exists(gt_path):
                    print(f"[DR] ADVERTENCIA: {gt_path} no encontrado.")
                    self._dr_gt_clouds.append(np.zeros((1, 3), dtype=np.float32))
                    missing += 1
                    continue
                pts = np.load(gt_path).astype(np.float32)
                # Escala de despliegue: los .npy están en metros reales (~3 m); se
                # multiplican por gt_scale para coincidir con la planta USD escalada.
                pts = pts * self.cfg.gt_scale
                # Traslación a world frame (env_origin=0 para env_0)
                pts_world = pts + self._plant_offset
                # Voxel dedup al mismo δ que coverage_delta para consistencia con GT actual
                vox = np.round(pts_world / self.cfg.dr_voxel_size).astype(np.int32)
                _, idx = np.unique(vox, axis=0, return_index=True)
                self._dr_gt_clouds.append(pts_world[idx])

            n_pts = [len(c) for c in self._dr_gt_clouds]
            print(
                f"[DR] {self._dr_n_plants - missing}/100 GT clouds cargados. "
                f"Puntos: min={min(n_pts)}, max={max(n_pts)}, media={int(np.mean(n_pts))}"
            )
            # Per-env GT state — el primer _reset_idx randomizará las plantas
            _cloud0 = self._dr_gt_clouds[0]
            self._gt_trees: list = [KDTree(_cloud0)] * self.num_envs
            self._gt_ns: list[int] = [len(_cloud0)] * self.num_envs
            # Mantener aliases escalares para compatibilidad con non-DR (no se usan en DR)
            self._gt_cloud = _cloud0
            self._gt_tree  = self._gt_trees[0]
            self._gt_n     = self._gt_ns[0]
            return

        # ── Non-DR: GT cloud único ───────────────────────────────────────── #
        gt_path = self.cfg.gt_cloud_path
        if not os.path.exists(gt_path):
            print(f"[GT] ADVERTENCIA: no se encontró {gt_path}. Coverage = 0 siempre.")
            self._gt_cloud = np.zeros((1, 3), dtype=np.float32)
            self._gt_tree  = KDTree(self._gt_cloud)
            self._gt_n     = 0
            return
        self._gt_cloud = np.load(gt_path).astype(np.float32) * self.cfg.gt_scale
        self._gt_tree  = KDTree(self._gt_cloud)
        self._gt_n     = len(self._gt_cloud)
        print(f"[GT] Cloud cargado: {self._gt_n} pts @ δ={self.cfg.coverage_delta}m desde {gt_path}")

    def _update_coverage(self, env_idx: int) -> float:
        """Coverage = fracción de puntos GT dentro de δ de algún hit acumulado."""
        n = self._gt_ns[env_idx] if self.cfg.use_domain_randomization else self._gt_n
        if n == 0:
            return 0.0
        return float(self._gt_covered[env_idx].sum()) / n

    def _compute_precision(self, env_idx: int) -> float:
        """Precision = fracción de puntos reconstruidos dentro de δ del GT."""
        rec = self._rec_cloud[env_idx]
        if len(rec) == 0:
            return 0.0
        if len(rec) > 2000:
            rec = rec[np.random.choice(len(rec), 2000, replace=False)]
        _tree = self._gt_trees[env_idx] if self.cfg.use_domain_randomization else self._gt_tree
        dists = _tree.query(rec)[0]
        return float((dists < self.cfg.coverage_delta).mean())

    def _get_rewards(self) -> torch.Tensor:
        rewards = torch.full((self.num_envs,), self.cfg.rew_scale_alive,
                             device=self.device)
        ig_step       = np.zeros(self.num_envs, dtype=np.float32)
        redundant_step = np.zeros(self.num_envs, dtype=np.float32)

        frontier_arr = np.zeros(self.num_envs, dtype=np.float32)

        for env_idx in range(self.num_envs):
            recall = self._update_coverage(env_idx)
            delta  = float(recall - self._prev_recall[env_idx])
            self._prev_recall[env_idx] = recall
            self._ep_cov_curve[env_idx].append(float(recall))

            rewards[env_idx] += delta * self.cfg.rew_scale_coverage

            # PPOv7: penalización de IG marginal bajo. Hace que una vista pobre
            # (Δcoverage < umbral) sea estrictamente peor que una informativa →
            # crea variance en los advantages (cuello de botella de PPOv3-v6).
            if self.cfg.use_marginal_ig_reward and delta < self.cfg.ig_low_threshold:
                shortfall = (self.cfg.ig_low_threshold - delta) / self.cfg.ig_low_threshold
                rewards[env_idx] += self.cfg.rew_scale_low_ig * float(shortfall)

            # Octree frontier reward: canal 6 = "others" (incertidumbre)
            frontier = float(self._last_obs_hist[env_idx, :, 6].mean())
            delta_frontier = float(frontier - self._prev_frontier[env_idx])
            self._prev_frontier[env_idx] = frontier
            # Reducir incertidumbre (delta_frontier < 0) → reward positivo
            rewards[env_idx] += (-delta_frontier) * self.cfg.rew_scale_frontier
            frontier_arr[env_idx] = frontier

            # Per-episode accumulators
            self._ep_steps[env_idx]  += 1
            pos_idx = int(self._current_position_idx[env_idx])
            if pos_idx in self._visited_positions[env_idx]:
                rewards[env_idx] += self.cfg.rew_scale_revisit
            self._visited_positions[env_idx].add(pos_idx)
            self._ep_pos_indices[env_idx].append(pos_idx)
            self._ep_ig_sum[env_idx] += delta
            is_redundant = 1.0 if delta < 1e-5 else 0.0
            self._ep_zero_ig[env_idx] += int(is_redundant)
            if recall >= 0.80 and self._views_to_80[env_idx] < 0:
                self._views_to_80[env_idx] = int(self.movement_count_buf[env_idx].item())
            if recall >= 0.90 and self._views_to_90[env_idx] < 0:
                self._views_to_90[env_idx] = int(self.movement_count_buf[env_idx].item())

            ig_step[env_idx]        = delta
            redundant_step[env_idx] = is_redundant

            # Milestone bonuses (once per milestone per episode)
            for m_idx, m_thresh in enumerate(self.cfg.milestone_thresholds):
                if recall >= m_thresh and not self._milestone_awarded[env_idx][m_idx]:
                    self._milestone_awarded[env_idx][m_idx] = True
                    rewards[env_idx] += self.cfg.rew_scale_milestone

            # Success bonus (once per episode, at f1_success_threshold=0.97)
            if recall >= self.cfg.f1_success_threshold and not self._success_awarded[env_idx]:
                self._success_awarded[env_idx] = True
                remaining_frac = 1.0 - (
                    self.movement_count_buf[env_idx].item() / self.cfg.max_movements
                )
                rewards[env_idx] += (
                    self.cfg.rew_scale_success
                    + self.cfg.rew_scale_efficiency * remaining_frac
                )
                print(f"[GT] env={env_idx} ✓ coverage={recall:.3f} "
                      f"steps={self.movement_count_buf[env_idx].item()}"
                      f"/{self.cfg.max_movements}  "
                      f"bonus={self.cfg.rew_scale_success + self.cfg.rew_scale_efficiency * remaining_frac:.2f}")

            # Timeout penalty (no success)
            if (self.movement_count_buf[env_idx].item() >= self.cfg.max_movements
                    and not self._success_awarded[env_idx]):
                rewards[env_idx] += self.cfg.rew_scale_timeout

        # ── Log to tensorboard via extras["log"] ──────────────────────────────
        def _t(v):
            return torch.tensor(v, dtype=torch.float32, device=self.device)

        log = self.extras.setdefault("log", {})
        log["metrics/coverage_mean"]   = _t(float(np.mean(self._prev_recall)))
        log["metrics/ig_per_step"]     = _t(float(np.mean(ig_step)))
        log["metrics/redundant_ratio"] = _t(float(np.mean(redundant_step)))
        log["metrics/frontier_ratio"]  = _t(float(np.mean(frontier_arr)))
        if self._mbuf_coverage:
            log["episode/coverage_at_termination"] = _t(float(np.mean(self._mbuf_coverage)))
            log["episode/views_to_80"]             = _t(float(np.mean(self._mbuf_views80)))
            log["episode/views_to_90"]             = _t(float(np.mean(self._mbuf_views90)))
            log["episode/steps"]                   = _t(float(np.mean(self._mbuf_ep_steps)))
        if self._mbuf_cov1:
            log["episode/coverage_at_view1"] = _t(float(np.mean(self._mbuf_cov1)))
            log["episode/coverage_at_view3"] = _t(float(np.mean(self._mbuf_cov3)))
            log["episode/coverage_at_view5"] = _t(float(np.mean(self._mbuf_cov5)))
            log["episode/coverage_auc"]      = _t(float(np.mean(self._mbuf_auc)))

        return rewards

    # ── Best-episode recording ─────────────────────────────────────────────── #

    def _dump_episode(self, env_idx: int, coverage: float, base_dir: str,
                      tag: str, extra_info: str = "") -> str:
        """Vuelca nube por paso + posiciones + metadatos a base_dir/tag.

        Hace rolling: borra cualquier carpeta anterior en base_dir (solo se
        conserva el mejor). Devuelve la ruta de salida.
        """
        import shutil
        steps  = int(self._ep_steps[env_idx])
        outdir = os.path.join(base_dir, tag)

        # Borrar carpeta anterior (rolling best — solo guardamos el mejor)
        for old in os.listdir(base_dir):
            old_path = os.path.join(base_dir, old)
            if os.path.isdir(old_path):
                shutil.rmtree(old_path)

        os.makedirs(outdir, exist_ok=True)
        origin = self.scene.env_origins[env_idx].cpu().numpy()

        # Nube LiDAR por cada paso visitado
        for i, cloud_local in enumerate(self._ep_step_clouds[env_idx]):
            _write_ply_xyz(cloud_local + origin, os.path.join(outdir, f"step_{i:02d}.ply"))

        # Posiciones visitadas con scalar visit_order
        indices = self._ep_pos_indices[env_idx]
        if indices:
            pos_world = self.cylinder_positions[indices] + origin
            _write_ply_with_scalar(
                pos_world,
                np.arange(len(indices), dtype=np.float32),
                os.path.join(outdir, "positions.ply"),
            )

        # Metadatos en texto plano
        algo = getattr(self.cfg, "algo_name", "unknown").upper()
        with open(os.path.join(outdir, "info.txt"), "w") as f:
            f.write(f"algorithm: {algo}\n")
            f.write(f"coverage: {coverage:.4f}\n")
            f.write(f"steps: {steps}\n")
            if extra_info:
                f.write(extra_info if extra_info.endswith("\n") else extra_info + "\n")
            f.write("\nstep  pos_idx       x       y       z\n")
            for i, idx in enumerate(indices):
                p = self.cylinder_positions[idx] + origin
                f.write(f"{i:4d}  {idx:6d}  {p[0]:7.3f} {p[1]:7.3f} {p[2]:7.3f}\n")

        return outdir

    def _save_best_episode(self, env_idx: int, coverage: float) -> None:
        """Guarda nube por paso + posiciones del mejor episodio por cobertura."""
        steps  = int(self._ep_steps[env_idx])
        algo   = getattr(self.cfg, "algo_name", "unknown").upper()
        tag    = f"cov{coverage:.3f}_steps{steps:02d}_{algo}"
        outdir = self._dump_episode(env_idx, coverage, self._best_ep_dir, tag)
        print(f"[NBV] ★ Nuevo mejor episodio (cobertura): "
              f"cov={coverage:.3f}  pasos={steps}  → {outdir}/")

    def _save_best_views80_episode(self, env_idx: int, coverage: float,
                                   views80: int) -> None:
        """Guarda el episodio que alcanza 80% de cobertura en menos pasos."""
        algo   = getattr(self.cfg, "algo_name", "unknown").upper()
        tag    = f"views80_{views80:02d}_cov{coverage:.3f}_{algo}"
        outdir = self._dump_episode(
            env_idx, coverage, self._best_views80_dir, tag,
            extra_info=f"views_to_80: {views80}\n",
        )
        print(f"[NBV] ★ Nuevo mejor episodio (eficiencia 80%): "
              f"views_to_80={views80}  cov={coverage:.3f}  → {outdir}/")

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.movement_count_buf >= self.cfg.max_movements
        success  = torch.tensor(self._success_awarded, dtype=torch.bool, device=self.device)
        done     = success | time_out

        # Push episode-level metrics to ring buffers for any finishing env
        if done.any():
            for env_idx in done.nonzero(as_tuple=True)[0].cpu().tolist():
                steps = max(int(self._ep_steps[env_idx]), 1)
                self._mbuf_coverage.append(float(self._prev_recall[env_idx]))
                v80 = self._views_to_80[env_idx]
                self._mbuf_views80.append(float(v80 if v80 >= 0 else self.cfg.max_movements))
                v90 = self._views_to_90[env_idx]
                self._mbuf_views90.append(float(v90 if v90 >= 0 else self.cfg.max_movements))
                self._mbuf_ep_steps.append(float(steps))
                # Vista temprana: coverage@k (mantiene el valor final si terminó antes
                # por éxito) y AUC = coverage promedio sobre un horizonte fijo de
                # max_movements vistas (curva más rápida → AUC mayor).
                curve = self._ep_cov_curve[env_idx]
                if curve:
                    final = curve[-1]
                    cov_at = lambda k: float(curve[k - 1]) if len(curve) >= k else float(final)
                    self._mbuf_cov1.append(cov_at(1))
                    self._mbuf_cov3.append(cov_at(3))
                    self._mbuf_cov5.append(cov_at(5))
                    M = max(int(self.cfg.max_movements), len(curve))
                    padded = curve + [final] * (M - len(curve))
                    self._mbuf_auc.append(float(sum(padded[:M]) / M))
                    self._all_cov_curves.append({"env_idx": env_idx, "curve": list(curve)})

        died = success
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == 0:
            return

        super()._reset_idx(env_ids)

        if self.cfg.use_domain_randomization:
            # ── DR: seleccionar planta aleatoria, swap GT cloud ─────────── #
            # Limpiar el octree semántico de los envs que se resetean
            self._reset_octree(list(env_ids))
            from scipy.spatial import KDTree as _KDTree
            # USD del dataset son Z-up → identidad (no rotación 90°X)
            dr_quat = torch.tensor(self._dr_plant_quat, dtype=torch.float32).unsqueeze(0)

            # Asegurar slots únicos: slots en uso por envs que NO se resetean
            resetting_set = set(int(e) for e in env_ids)
            slots_in_use = set(
                int(self._dr_active_plant_idx[e])
                for e in range(self.num_envs)
                if e not in resetting_set
            )
            available = [s for s in range(self._dr_n_plants) if s not in slots_in_use]
            np.random.shuffle(available)

            for i, env_idx in enumerate(env_ids):
                prev_slot = int(self._dr_active_plant_idx[env_idx])
                new_slot  = available[i % len(available)]

                env_origin = self.scene.env_origins[env_idx].cpu().numpy()
                active_pos = env_origin + self._plant_offset  # posición activa world
                park_x_old = self._dr_park_x_base + prev_slot * self._dr_park_spacing

                # Teleportar nueva planta a posición activa
                self._dr_xforms[new_slot].set_world_poses(
                    positions=torch.tensor(active_pos, dtype=torch.float32).unsqueeze(0),
                    orientations=dr_quat,
                )
                # Parkear planta anterior (si cambia)
                if prev_slot != new_slot:
                    self._dr_xforms[prev_slot].set_world_poses(
                        positions=torch.tensor(
                            [park_x_old, 0.0, 0.0], dtype=torch.float32
                        ).unsqueeze(0),
                        orientations=dr_quat,
                    )

                # Actualizar posiciones en el buffer del raycaster (por env)
                active_pos_t = torch.tensor(active_pos, dtype=torch.float32, device=self.device)
                self.lidar._mesh_positions_w[env_idx, new_slot, :] = active_pos_t
                if prev_slot != new_slot:
                    self.lidar._mesh_positions_w[env_idx, prev_slot, :] = torch.tensor(
                        [park_x_old, 0.0, 0.0], dtype=torch.float32, device=self.device
                    )

                self._dr_active_plant_idx[env_idx] = new_slot

                # Swap GT cloud: _dr_gt_clouds están en frame LOCAL (env_origin=[0,0,0]).
                # NO añadir env_origin aquí — el query_ball_point usa hits en frame local.
                pts_local = self._dr_gt_clouds[new_slot]
                self._gt_trees[env_idx] = _KDTree(pts_local)
                self._gt_ns[env_idx]    = len(pts_local)

                # Actualizar buffers de pose de la planta (quat identidad para USD Z-up)
                self._plant_pos_w[env_idx]  = active_pos_t
                self._plant_quat_w[env_idx] = torch.tensor(
                    self._dr_plant_quat, dtype=torch.float32, device=self.device
                )

        else:
            # ── Non-DR: planta en posición fija ─────────────────────────── #
            base_plant_pos = torch.tensor(self._plant_offset, device=self.device)
            new_plant_pos  = self.scene.env_origins[env_ids] + base_plant_pos
            new_plant_quat = self._plant_initial_quat.unsqueeze(0).repeat(len(env_ids), 1)

            for i, env_idx in enumerate(env_ids):
                self._maiz_xforms[env_idx].set_world_poses(
                    positions=new_plant_pos[i:i+1].cpu(),
                    orientations=new_plant_quat[i:i+1].cpu(),
                )

            self._plant_pos_w[env_ids]  = new_plant_pos
            self._plant_quat_w[env_ids] = new_plant_quat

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
            self.lidar._mesh_positions_w[env_ids, 0:n_maiz] = (
                mesh_pos_world.unsqueeze(1).expand(-1, n_maiz, -1)
            )

        # ── Reset LiDAR a posición inicial (común a DR y non-DR) ────────── #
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

        # Guardar mejores episodios antes de limpiar los buffers
        for env_idx in env_ids:
            cov = float(self._prev_recall[env_idx])
            if not self._ep_step_clouds[env_idx]:
                continue
            # (1) mejor por cobertura
            if cov > self._best_episode_cov:
                self._best_episode_cov = cov
                self._save_best_episode(env_idx, cov)
            # (2) mejor por eficiencia: menos pasos para alcanzar 80%
            v80 = int(self._views_to_80[env_idx])
            if 0 <= v80 < self._best_views80:
                self._best_views80 = v80
                self._save_best_views80_episode(env_idx, cov, v80)

        # Limpiar buffer de acumulación y todos los contadores por episodio
        for env_idx in env_ids:
            self._cloud_buffers[env_idx]  = np.empty((0, 3), dtype=np.float32)
            _n = self._gt_ns[env_idx] if self.cfg.use_domain_randomization else self._gt_n
            self._gt_covered[env_idx]     = np.zeros(_n, dtype=bool)
            self._rec_cloud[env_idx]      = np.empty((0, 3), dtype=np.float32)
            self._prev_recall[env_idx]    = 0.0
            self._success_awarded[env_idx] = False
            self._ep_ig_sum[env_idx]      = 0.0
            self._ep_zero_ig[env_idx]     = 0
            self._ep_steps[env_idx]       = 0
            self._views_to_80[env_idx]    = -1
            self._views_to_90[env_idx]    = -1
            self._prev_frontier[env_idx]  = 0.0
            self._milestone_awarded[env_idx] = np.zeros(
                len(self.cfg.milestone_thresholds), dtype=bool)
            self._ep_step_clouds[env_idx] = []
            self._ep_pos_indices[env_idx] = []
            self._ep_cov_curve[env_idx]   = []
            self._visited_positions[env_idx] = set()
