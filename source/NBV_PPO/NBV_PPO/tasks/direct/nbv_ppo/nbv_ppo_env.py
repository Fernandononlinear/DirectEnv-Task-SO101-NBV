# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.assets import RigidObject
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg, MultiMeshRayCasterCfg

from .Proceso_lidar_poinnet import pointnet_process
from .pointnet import PointNetSegHead

import numpy as np
import threading

from .nbv_ppo_env_cfg import NbvPpoEnvCfg


class NbvPpoEnv(DirectRLEnv):
    cfg: NbvPpoEnvCfg

    def __init__(self, cfg: NbvPpoEnvCfg, render_mode: str | None = None, **kwargs):

        # ================================================================
        # 1. CONSTRUCTOR BASE
        # ================================================================
        super().__init__(cfg, render_mode, **kwargs)
        print(f"[DEBUG] maiz default_root_state[0]: {self.maiz.data.default_root_state[0].cpu().numpy()}")

        # ================================================================
        # 2. BUFFERS Y MODELO POINTNET
        # ================================================================
        self.movement_count_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )

        print(f"Entorno ejecutándose en: {self.device}")
        self.seg_model = PointNetSegHead(
            num_points=self.cfg.num_points_lidar,
            m=self.cfg.num_classes,
        ).to(self.device)

        try:
            path_pesos = "/home/fondecyt/NBV/NBV_PPO/source/NBV_PPO/NBV_PPO/tasks/direct/nbv_ppo/best_model.pth"
            self.seg_model.load_state_dict(
                torch.load(path_pesos, map_location=self.device, weights_only=False)
            )
            print("¡ÉXITO! Pesos de PointNet cargados.")
        except Exception as e:
            print(f"ERROR cargando pesos PointNet: {e}")

        # ================================================================
        # 3. ROBOT
        # ================================================================
        self.motor_idxs, _ = self.robot.find_joints(".*")
        self.target_pos = self.robot.data.default_joint_pos.clone()

        # ================================================================
        # 4. HABILITAR EXTENSIÓN ROS2 EN OMNIVERSE
        # ================================================================
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)

        # ================================================================
        # 5. BUFFER OCTOMAP 3D  (reemplaza ESDF + nvblox)
        # ================================================================
        self._octomap_size = (
            self.cfg.octomap_grid_x
            * self.cfg.octomap_grid_y
            * self.cfg.octomap_grid_z
        )  # 20*20*20 = 8000
        # 0.5 = desconocido, 0.0 = libre, 1.0 = ocupado
        self._octomap_buf  = np.full(self._octomap_size, 0.5, dtype=np.float32)
        self._octomap_lock = threading.Lock()
        self._octomap_received = False

        # ================================================================
        # 6. INICIALIZACIÓN ROS2
        # ================================================================
        self._ros_enabled = False
        try:
            import rclpy
            from sensor_msgs.msg import PointCloud2, PointField
            from geometry_msgs.msg import TransformStamped
            from std_msgs.msg import Float32MultiArray
            from sensor_msgs.msg import JointState
            from tf2_ros import TransformBroadcaster
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

            try:
                if not rclpy.ok():
                    rclpy.init()
            except Exception:
                pass  # Isaac Sim ya lo inicializó

            self._ros_node = rclpy.create_node("isaac_lab_nbv_publisher")

            # --- Publisher: nube de puntos para octomap_server2 ---
            qos_sensor = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self._pc_pub = self._ros_node.create_publisher(
                PointCloud2, "/nbv/plant_pointcloud", qos_sensor
            )

            # --- Publisher: joint states (para RViz / debug) ---
            self._joint_state_pub = self._ros_node.create_publisher(
                JointState, "/joint_states", 10
            )
            self._joint_names = [
                "shoulder_pan", "shoulder_lift", "elbow_flex",
                "wrist_flex", "wrist_roll", "gripper",
            ]

            # --- TF broadcaster (base_link para octomap_server2) ---
            self._tf_broadcaster = TransformBroadcaster(self._ros_node)

            # --- Suscriptor: grid de Octomap desde octomap_to_grid_node ---
            self._octomap_sub = self._ros_node.create_subscription(
                Float32MultiArray,
                self.cfg.octomap_topic,       # "/nbv/octomap_grid" por defecto
                self._cb_octomap,
                10,
            )
            print(f"[ROS2] ✅ Suscrito a {self.cfg.octomap_topic}")

            # --- Hilo de spin ---
            self._ros_thread = threading.Thread(
                target=rclpy.spin,
                args=(self._ros_node,),
                daemon=True,
            )
            self._ros_thread.start()

            self._ros_enabled = True
            print("[ROS2] ✅ Nodo inicializado correctamente")

        except Exception as e:
            print(f"[ROS2] ⚠️  No disponible, continuando sin bridge: {e}")
            self._ros_enabled = False

    # ====================================================================
    # CALLBACK OCTOMAP
    # ====================================================================

    def _cb_octomap(self, msg):
        """
        Recibe Float32MultiArray[8000] desde octomap_to_grid_node.
        Valores: 0.0 = libre, 1.0 = ocupado, 0.5 = desconocido.
        """
        data = np.array(msg.data, dtype=np.float32)
        buf  = np.full(self._octomap_size, 0.5, dtype=np.float32)
        n    = min(len(data), self._octomap_size)
        buf[:n] = data[:n]
        with self._octomap_lock:
            self._octomap_buf      = buf
            self._octomap_received = True

    # ====================================================================
    # TF BROADCASTER
    # ====================================================================

    def _publish_robot_base_tf(self):
        from geometry_msgs.msg import TransformStamped
        tf_msg = TransformStamped()
        tf_msg.header.stamp       = self._ros_node.get_clock().now().to_msg()
        tf_msg.header.frame_id    = "world"
        tf_msg.child_frame_id     = "base_link"
        tf_msg.transform.translation.x = 0.0
        tf_msg.transform.translation.y = 0.0
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.w    = 1.0
        self._tf_broadcaster.sendTransform(tf_msg)

    # ====================================================================
    # SETUP SCENE
    # ====================================================================

    def _setup_scene(self):
        self.cfg.robot_cfg.spawn.func(
            "/World/envs/env_0/Robot", self.cfg.robot_cfg.spawn
        )
        self.cfg.maiz_cfg.spawn.func(
            "/World/envs/env_0/Maiz",
            self.cfg.maiz_cfg.spawn,
            translation=[0, -0.35, 0],
        )

        sim_utils.spawn_ground_plane("/World/ground", sim_utils.GroundPlaneCfg())
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        self.robot = Articulation(self.cfg.robot_cfg)
        self.maiz  = RigidObject(self.cfg.maiz_cfg)

        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["maiz"]  = self.maiz

        self.scene.clone_environments(copy_from_source=False)

        self.lidar = self.cfg.sensor_cfg.class_type(self.cfg.sensor_cfg)
        self.scene.sensors["ray_caster"] = self.lidar

    # ====================================================================
    # PRE-PHYSICS STEP
    # ====================================================================

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """
        Mapea acciones [-1,1] a posición XYZ en el cilindro de muestreo.
        """
        self.actions = actions.clone()

        action_theta = self.actions[:, 0]
        action_z     = self.actions[:, 1]

        # theta: [-1,1] → [0, π]  (semicírculo frontal)
        theta = (action_theta + 1.0) * (math.pi / 2.0)
        # z:     [-1,1] → [0, height]
        z = (action_z + 1.0) * (self.cfg.height / 2.0)

        x = self.cfg.radius * torch.cos(theta)
        y = self.cfg.radius * torch.sin(theta)

        self.target_xyz = torch.stack([x, y, z], dim=-1)
        self.movement_count_buf += 1

    # ====================================================================
    # APPLY ACTION
    # ====================================================================

    def _apply_action(self) -> None:
        """
        Placeholder para IK.
        Implementar con DifferentialIKController cuando esté configurado.
        """
        pass

    # ====================================================================
    # GET OBSERVATIONS
    # ====================================================================

    def _get_observations(self) -> dict:
        # --- 1. Lidar hits en coordenadas mundo → coordenadas locales ---
        hits_w      = self.lidar.data.ray_hits_w
        lidar_pos   = self.lidar.data.pos_w.unsqueeze(1)
        lidar_local = hits_w - lidar_pos

        # Sanear NaN/Inf antes de PointNet
        lidar_local_saneado = torch.nan_to_num(
            lidar_local, nan=0.0, posinf=10.0, neginf=-10.0
        )

        # --- 2. PointNet segmentation ---
        seg_results = pointnet_process(lidar_local, self.seg_model, self.device)
        self.clases_predichas = seg_results.clone()

        # --- 3. Debug periódico ---
        if self.common_step_counter % 100 == 0:
            print(f"[DEBUG] lidar_pos env_0:  {self.lidar.data.pos_w[0].cpu().numpy()}")
            print(f"[DEBUG] robot pos env_0:  {self.robot.data.root_pos_w[0].cpu().numpy()}")
            print(f"[DEBUG] maiz pos env_0:   {self.maiz.data.root_pos_w[0].cpu().numpy()}")
            valid_mask = torch.isfinite(hits_w[0]).all(dim=-1)
            print(f"[DEBUG] rayos válidos:    {valid_mask.sum()}/13440")

        # --- 4. Publicar nube de puntos hacia octomap_server2 ---
        if self._ros_enabled:
            try:
                self._publish_robot_base_tf()
                self._publish_organized_pointcloud(hits_w)
            except Exception as e:
                print(f"[ROS2] Error publicando nube: {e}")

        # --- 5. Publicar joint states (RViz) ---
        if self._ros_enabled:
            try:
                from sensor_msgs.msg import JointState
                js = JointState()
                js.header.stamp  = self._ros_node.get_clock().now().to_msg()
                js.header.frame_id = ""
                js.name     = self._joint_names
                joint_pos   = self.robot.data.joint_pos[0, self.motor_idxs].cpu().numpy().tolist()
                if len(joint_pos) < 6:
                    joint_pos.append(0.0)
                js.position = joint_pos
                js.velocity = [0.0] * len(js.name)
                js.effort   = [0.0] * len(js.name)
                self._joint_state_pub.publish(js)
            except Exception:
                pass

        # --- 6. Leer buffer de Octomap ---
        with self._octomap_lock:
            octomap_np = self._octomap_buf.copy()

        # Debug periódico del Octomap
        if self.common_step_counter % 200 == 0:
            ocupados = (octomap_np > 0.6).sum()
            libres   = (octomap_np < 0.4).sum()
            descon   = ((octomap_np >= 0.4) & (octomap_np <= 0.6)).sum()
            pct_obs  = 100.0 * (ocupados + libres) / self._octomap_size
            print(
                f"[OCTOMAP] Step {self.common_step_counter}: "
                f"ocupados={ocupados}, libres={libres}, desconocidos={descon} "
                f"| observado={pct_obs:.1f}% "
                f"| recibido={self._octomap_received}"
            )

        octomap_tensor = torch.from_numpy(octomap_np).to(self.device)
        # Expandir a todos los entornos (todos comparten el mismo mapa global)
        octomap_obs = octomap_tensor.unsqueeze(0).expand(self.num_envs, -1)

        # --- 7. Ensamblar observación ---
        # joints: [num_envs, 6]
        obs_joints = self.robot.data.joint_pos[:, self.motor_idxs]

        # seg_lidar: normalizar clases [0,10] → [0,1], aplanar → [num_envs, 13440]
        seg_obs_flat = (seg_results.float() / (self.cfg.num_classes - 1.0)).view(
            self.num_envs, -1
        )

        # obs total: [num_envs, 21446]
        obs = torch.cat([obs_joints, seg_obs_flat, octomap_obs], dim=-1)
        return {"policy": obs}

    # ====================================================================
    # PUBLICAR NUBE ORGANIZADA → octomap_server2
    # ====================================================================

    def _publish_organized_pointcloud(self, hits_w: torch.Tensor):
        """
        Publica PointCloud2 organizada (70×192) con NaN en rayos vacíos.
        octomap_server2 entiende nubes no densas correctamente.
        """
        from sensor_msgs.msg import PointCloud2, PointField

        LIDAR_HEIGHT = 70
        LIDAR_WIDTH  = 192

        pts = hits_w[0].cpu().numpy().astype(np.float32)  # [13440, 3]

        total = LIDAR_HEIGHT * LIDAR_WIDTH
        if pts.shape[0] < total:
            pad  = np.full((total - pts.shape[0], 3), np.nan, dtype=np.float32)
            pts  = np.vstack([pts, pad])
        else:
            pts = pts[:total]

        # inf → NaN  (octomap acepta NaN, no inf)
        pts = np.where(np.isinf(pts), np.nan, pts)
        # Rayos que no golpearon nada quedan en (0,0,0); marcarlos como inválidos
        zeros_mask = (pts == 0.0).all(axis=1)
        pts[zeros_mask] = np.nan

        pts_organized = pts.reshape(LIDAR_HEIGHT, LIDAR_WIDTH, 3)

        msg = PointCloud2()
        msg.header.stamp     = self._ros_node.get_clock().now().to_msg()
        msg.header.frame_id  = "base_link"
        msg.height     = LIDAR_HEIGHT
        msg.width      = LIDAR_WIDTH
        msg.is_dense   = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name="x", offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8,  datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 12
        msg.row_step   = 12 * LIDAR_WIDTH
        msg.data       = pts_organized.tobytes()
        self._pc_pub.publish(msg)

    # ====================================================================
    # REWARDS
    # ====================================================================

    def _get_rewards(self) -> torch.Tensor:
        # Escalas
        scale_step_penalty = -0.01
        scale_points_seen  =  0.001
        scale_target_class =  0.005
        scale_octomap_gain =  0.002   # recompensa por descubrir voxeles nuevos

        # A) Castigo por movimiento
        rew_step = torch.full(
            (self.num_envs,), scale_step_penalty, device=self.device
        )

        # B) Recompensa por puntos lidar válidos
        hits_w          = self.lidar.data.ray_hits_w
        valid_hits_mask = torch.isfinite(hits_w).all(dim=-1)
        rew_points      = valid_hits_mask.sum(dim=-1).float() * scale_points_seen

        # C) Recompensa por clases de planta detectadas
        rew_classes = torch.zeros(self.num_envs, device=self.device)
        if hasattr(self, "clases_predichas"):
            target_classes = [1, 2, 3]
            mask_clases = torch.zeros_like(valid_hits_mask)
            for cls in target_classes:
                mask_clases |= (self.clases_predichas == cls)
            rew_classes = (mask_clases & valid_hits_mask).sum(dim=-1).float() * scale_target_class

        # D) Recompensa por exploración nueva en el Octomap
        rew_octomap = self._reward_octomap_exploration() * scale_octomap_gain

        return rew_step + rew_points + rew_classes + rew_octomap

    def _reward_octomap_exploration(self) -> torch.Tensor:
        """
        Premia cuando el porcentaje de voxeles observados (no desconocidos) aumenta.
        Usa una variable de estado para comparar con el step anterior.
        """
        with self._octomap_lock:
            octomap_np = self._octomap_buf.copy()

        # Fracción de voxeles ya observados (libre o ocupado)
        observados = ((octomap_np < 0.4) | (octomap_np > 0.6)).sum()
        pct_actual = float(observados) / self._octomap_size

        # Comparar con el step anterior
        if not hasattr(self, "_prev_octomap_pct"):
            self._prev_octomap_pct = pct_actual
            ganancia = 0.0
        else:
            ganancia = max(0.0, pct_actual - self._prev_octomap_pct)
            self._prev_octomap_pct = pct_actual

        # Misma ganancia para todos los entornos (mapa compartido)
        return torch.full(
            (self.num_envs,), ganancia, device=self.device, dtype=torch.float32
        )

    # ====================================================================
    # DONES
    # ====================================================================

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.movement_count_buf >= self.cfg.max_movements
        died     = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return died, time_out

    # ====================================================================
    # RESET
    # ====================================================================

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == 0:
            return

        super()._reset_idx(env_ids)

        # Robot: posición y articulaciones
        default_root = self.robot.data.default_root_state[env_ids].clone()
        default_root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(default_root[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids=env_ids)

        default_joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        default_joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)
        self.robot.set_joint_position_target(default_joint_pos, env_ids=env_ids)

        # Maiz: posición absoluta = origen del entorno + offset [0, -0.35, 0]
        default_root_state_maiz = self.maiz.data.default_root_state[env_ids].clone()
        for i, env_id in enumerate(env_ids):
            origin = self.scene.env_origins[env_id]
            default_root_state_maiz[i, 0] = float(origin[0]) + 0.0
            default_root_state_maiz[i, 1] = float(origin[1]) + (-0.35)
            default_root_state_maiz[i, 2] = float(origin[2]) + 0.0
        self.maiz.write_root_state_to_sim(default_root_state_maiz, env_ids)

        # Reset de buffers de episodio
        self.robot.reset(env_ids)
        self.maiz.reset(env_ids)
        self.movement_count_buf[env_ids] = 0

        # Reset del tracking de exploración del Octomap
        if hasattr(self, "_prev_octomap_pct"):
            del self._prev_octomap_pct