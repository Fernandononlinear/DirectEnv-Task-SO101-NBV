# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors.ray_caster import RayCasterCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import LidarPatternCfg
import torch
import traceback


SO101_Cfg = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UrdfFileCfg(
        fix_base=True,
        replace_cylinders_with_capsules=True,
        asset_path="/home/fondecyt/Documents/SO-ARM100/Simulation/SO101/so101_new_calib.urdf",
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        rot=(0.7071, 0.0, 0.0, -0.7071),
        joint_pos={
            "shoulder_pan":  0.0,
            "shoulder_lift": -1.57,
            "elbow_flex":    1.57,
            "wrist_flex":   -1.0,
            "wrist_roll":    1.57,
            "gripper":       0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_.*", "elbow_flex", "wrist_.*"],
            effort_limit_sim=1.9,
            velocity_limit_sim=1.5,
            stiffness={
                "shoulder_pan":  200.0,
                "shoulder_lift": 170.0,
                "elbow_flex":    120.0,
                "wrist_flex":     80.0,
                "wrist_roll":     50.0,
            },
            damping={
                "shoulder_pan":  80.0,
                "shoulder_lift": 65.0,
                "elbow_flex":    45.0,
                "wrist_flex":    30.0,
                "wrist_roll":    20.0,
            },
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            effort_limit_sim=2.5,
            velocity_limit_sim=1.5,
            stiffness=60.0,
            damping=20.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of SO-ARM robot arm."""

maiz = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Maiz",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/fondecyt/Documents/Modelos_isaaclab/Cornmodel_lowpoly.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            kinematic_enabled=True,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        scale=[0.2, 0.2, 0.2],
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, -4.95, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
    ),
)

MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
    prim_path="/World/envs/env_.*/Robot/gripper_link",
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
        rot=(0.7071, 0.0, 0.7071, 0.0),
    ),
    debug_vis=True,
)


@configclass
class NbvPpoEnvCfg(DirectRLEnvCfg):
    # --- env timing ---
    decimation = 2
    episode_length_s = 5.0
    max_movements = 25

    # --- spaces ---
    # joints(6) + seg_lidar(13440) + octomap_3d(8000) = 21446
    action_space = 6
    observation_space = 21446
    state_space = 0

    # --- PointNet params ---
    num_classes = 11
    num_points_lidar = 144

    # --- Octomap grid params ---
    # Grid 3D de 20x20x20 = 8000 voxeles
    # Resolución 0.05 m/voxel → cubre un cubo de 1m³ centrado en la planta
    octomap_grid_x = 20
    octomap_grid_y = 20
    octomap_grid_z = 20
    octomap_resolution = 0.05   # metros por voxel
    # Origen del grid en coordenadas del frame base_link
    # (esquina inferior-trasera-izquierda del volumen de interés)
    octomap_origin_x = -0.5
    octomap_origin_y = -0.85    # planta está en y=-0.35, con 0.5m de margen
    octomap_origin_z = -0.5
    # Topic que publica el nodo octomap_to_grid_node.py
    octomap_topic = "/nbv/octomap_grid"

    # --- simulation ---
    sim: SimulationCfg = SimulationCfg(dt=1 / 240, render_interval=decimation)

    # --- assets ---
    robot_cfg: ArticulationCfg = SO101_Cfg
    maiz_cfg: RigidObjectCfg = maiz

    # --- sensor ---
    sensor_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterSensor

    # --- scene ---
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=6, env_spacing=4.0, replicate_physics=True
    )

    # --- cylinder sampling params (para _pre_physics_step) ---
    radius = 0.5
    height = 1.0

    # --- scales ---
    action_scale = 100.0
    rew_scale_alive = 1.0
    rew_scale_terminated = -2.0
    rew_num_points = 1.0

    # --- reset condition ---
    find_majority_points = 0.7