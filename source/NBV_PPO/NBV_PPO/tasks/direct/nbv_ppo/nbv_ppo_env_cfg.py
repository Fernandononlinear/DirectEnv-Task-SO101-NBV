# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.sim import spawn_ground_plane
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster_cfg import MultiMeshRayCasterCfg as MMCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import LidarPatternCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg


maiz = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Maiz",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/fondecyt/Documents/Modelos_isaaclab/Cornmodel_lowpoly.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            kinematic_enabled=True
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        scale=[1.0, 1.0, 1.0]
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, -4.95, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0)
    ),
)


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
    debug_vis=True,
)


@configclass
class NbvPpoEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 5.0
    max_movements = 25

    PARENT_PRIM_PATH = "/World"

    # spaces
    action_space = 100
    observation_space = 13440
    state_space = 0

    # pointnet
    num_classes = 11
    num_points_lidar = 144

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 240, render_interval=decimation)

    # maiz
    maiz_cfg: RigidObjectCfg = maiz

    # sensor
    sensor_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterSensor

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=6, env_spacing=4.0, replicate_physics=True)

    # NBV cylinder parameters
    nbv_cylinder_radius = 2.0
    nbv_cylinder_height = 2.5
    nbv_n_positions = 100

    # reward scales
    rew_scale_alive = -0.01
    rew_scale_points = 0.001
    rew_scale_classes = 0.005
    rew_scale_terminated = -2.0
