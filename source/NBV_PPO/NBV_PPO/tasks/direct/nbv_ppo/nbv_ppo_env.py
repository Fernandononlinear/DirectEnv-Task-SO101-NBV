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


from .nbv_ppo_env_cfg import NbvPpoEnvCfg


class NbvPpoEnv(DirectRLEnv):
    cfg: NbvPpoEnvCfg

    def __init__(self, cfg: NbvPpoEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.num_classes = 7       # Según tu notebook
        self.device = "cuda"
        self.seg_model = PointNetSegHead(
            num_points=self.num_points_lidar, 
            m=self.num_classes
        ).to(self.device)
        
        # 2. Cargar tus pesos (.pth)
        try:
            # Asegúrate de que el path sea el correcto
            pesos = torch.load("tu_modelo_entrenado.pth", map_location=self.device)
            self.seg_model.load_state_dict(pesos)
            self.seg_model.eval()
            print("¡ÉXITO! Pesos de PointNet cargados.")
        except Exception as e:
            print(f"ERROR cargando pesos: {e}")
        
        # Buscar el índice del joint
        self.motor_idxs, _ = self.robot.find_joints(".*")
        # Buffers para acciones y metas
        self.target_pos = self.robot.data.default_joint_pos.clone()
        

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
        
        # Opcional: Filtro de colisiones para CPU
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # 4. AHORA INICIALIZAMOS EL SENSOR
        # Como los clones ya existen, el regex "env_.*/Maiz" encontrará todos los maíces
        # 4. AHORA INICIALIZAMOS EL SENSOR (Forma robusta usando class_type)
        self.lidar = self.cfg.sensor_cfg.class_type(self.cfg.sensor_cfg)
        self.scene.sensors["ray_caster"] = self.lidar
        
        

        
       
        
        

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
    


    #5 effort joinst
    def _apply_action(self) -> None:
        self.robot.set_joint_effort_target(self.actions * self.cfg.action_scale, joint_ids=self.motor_idxs)


    """
    #proxima aplicacion de moveit, con target positiones
    def _apply_action(self) -> None:
        self.robot.set_joint_effort_target(self.actions * self.cfg.action_scale, joint_ids=self.wrist_idx)
    
    """


    def _get_observations(self) -> dict:
        obs = self.robot.data.joint_pos[:, self.motor_idxs]

        # 2. Datos del sensor
        lidar_pts_colission = self.lidar.data.ray_hits_w # [num_envs, 144, 3] (o similar)
        orientation_lidar = self.lidar.data.quat_w       # [num_envs, 4]
        
        # 🚨 EL FILTRO SALVAVIDAS 🚨
        # Reemplaza cualquier NaN con 0.0, los infinitos positivos con 10.0 (o tu límite) 
        # y los infinitos negativos con -10.0
        lidar_pts_colission = torch.nan_to_num(lidar_pts_colission, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # (Opcional, pero recomendado): Asegurarse de que los valores no sean estúpidamente grandes
        lidar_pts_colission = torch.clamp(lidar_pts_colission, min=-10.0, max=10.0) / 10.0  # Normalizamos a un rango razonable, ajusta el divisor según tu caso

        # Ahora sí, aplanamos y concatenamos de forma segura
        lidar_pts_flat = lidar_pts_colission.view(self.num_envs, -1) 
        orientation_flat = orientation_lidar.view(self.num_envs, -1) 
        
        obs = torch.cat([obs, orientation_flat, lidar_pts_flat], dim=-1)
        
        # 4. Unir todo en un solo tensor de tamaño [num_envs, 448]
        obs = torch.cat([obs, orientation_flat, lidar_pts_flat], dim=-1)
        # ¡Agrega este print justo antes del return!
        print("====== ATENCION: EL TAMAÑO DE LA OBSERVACION ES:", obs.shape, "======")

        
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:

        total_reward = torch.ones(self.num_envs, device=self.device)

        """total_reward = compute_rewards(
            self.cfg.rew_scale_alive,
            self.cfg.rew_scale_terminated,
            self.cfg.rew_scale_pole_pos,
            self.cfg.rew_scale_cart_vel,
            self.cfg.rew_scale_pole_vel,
            self.joint_pos[:, self._pole_dof_idx[0]],
            self.joint_vel[:, self._pole_dof_idx[0]],
            self.joint_pos[:, self._cart_dof_idx[0]],
            self.joint_vel[:, self._cart_dof_idx[0]],
            self.reset_terminated,
        )"""

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """self.joint_pos = self.robot.data.joint_pos
        self.joint_vel = self.robot.data.joint_vel

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        out_of_bounds = torch.any(torch.abs(self.joint_pos[:, self._cart_dof_idx]) > self.cfg.max_cart_pos, dim=1)
        out_of_bounds = out_of_bounds | torch.any(torch.abs(self.joint_pos[:, self._pole_dof_idx]) > math.pi / 2, dim=1)
        return out_of_bounds, time_out"""

        # Dones por límite de tiempo
        time_out = self.episode_length_buf >= self.max_episode_length - 1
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
        
        # 2. Mover el Maíz a su posición inicial (sumando el origen de su propio entorno)
        default_root_state_maiz = self.maiz.data.default_root_state[env_ids].clone()
        default_root_state_maiz[:, :3] += self.scene.env_origins[env_ids]
        self.maiz.write_root_state_to_sim(default_root_state_maiz, env_ids)

        # 3. Importante: Actualizar la memoria del objeto con el nuevo estado
        self.robot.reset(env_ids)
        self.maiz.reset(env_ids)


"""@torch.jit.script
def compute_rewards(
    rew_scale_alive: float,
    rew_scale_terminated: float,
    rew_scale_pole_pos: float,
    rew_scale_cart_vel: float,
    rew_scale_pole_vel: float,
    pole_pos: torch.Tensor,
    pole_vel: torch.Tensor,
    cart_pos: torch.Tensor,
    cart_vel: torch.Tensor,
    reset_terminated: torch.Tensor,
):
    rew_alive = rew_scale_alive * (1.0 - reset_terminated.float())
    rew_termination = rew_scale_terminated * reset_terminated.float()
    rew_pole_pos = rew_scale_pole_pos * torch.sum(torch.square(pole_pos).unsqueeze(dim=1), dim=-1)
    rew_cart_vel = rew_scale_cart_vel * torch.sum(torch.abs(cart_vel).unsqueeze(dim=1), dim=-1)
    rew_pole_vel = rew_scale_pole_vel * torch.sum(torch.abs(pole_vel).unsqueeze(dim=1), dim=-1)
    total_reward = rew_alive + rew_termination + rew_pole_pos + rew_cart_vel + rew_pole_vel
    return total_reward"""