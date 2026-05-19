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
from isaaclab.sensors import CameraCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg


maiz = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Maiz",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/fondecyt/Documents/Modelos_isaaclab/maize_corn_plant.usd",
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
        rot=(0.7071, 0.7071, 0.0, 0.0)
    ),
)


MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
    prim_path="/World/envs/env_.*/Lidar",
    mesh_prim_paths=[
        "/World/envs/env_.*/Maiz",
    ],
    update_period=0.02,
    max_distance=10.0,
    pattern_cfg=LidarPatternCfg(
        channels=70,
        vertical_fov_range=(-45, 45.0),
        horizontal_res=0.625,
        horizontal_fov_range=(-180.0, 180.0),
    ),
    offset=RayCasterCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0)
    ),
    debug_vis=False,
)


# RGB camera co-located with the LiDAR.
# convention="world" means forward=+X / up=+Z, matching _compute_look_at_quat.
# T_cam_lidar = identity (camera at same position/orientation as sensor).
CameraRGBSensor = CameraCfg(
    prim_path="/World/envs/env_.*/Camera",
    update_period=0.02,
    height=480,
    width=640,
    data_types=["rgb", "distance_to_image_plane"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 20.0),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        convention="world",
    ),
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
    # 100 candidates × 7 semantic channels (6 PTv3 classes + others)
    observation_space = 700
    state_space = 0

    # semantic octree obs dims (must match NbvPpoEnv constants)
    num_classes = 6          # PTv3: Soil, Stem, Leaf, Tassel, Corn, Pot
    num_points_lidar = 575   # columnas horizontales reales del LiDAR (para referencia)

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 240, render_interval=decimation)

    # maiz
    maiz_cfg: RigidObjectCfg = maiz

    # sensors
    sensor_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterSensor
    camera_cfg: CameraCfg = CameraRGBSensor

    # scene
    # num_envs=1: el octree semántico es único (construido solo desde env 0).
    # Con multi-env, envs 1-N ven el octree de env 0 → obs incoherente con su acción.
    # Para multi-env correcto se necesitarían N octrees independientes.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=4.0, replicate_physics=True)

    # NBV cylinder parameters
    nbv_cylinder_radius = 2.0
    nbv_cylinder_height = 2.5
    nbv_n_positions = 100

    # Ground-truth coverage
    gt_path = "/home/fondecyt/NBV/NBV_PPO/data/ground_truth.npz"
    f1_success_threshold = 0.90   # episodio exitoso al alcanzar 90% recall

    # reward scales
    rew_scale_alive      = -0.05  # penalidad por paso (incentiva eficiencia)
    rew_scale_coverage   =  2.0   # por cada 1% de recall nuevo (Δrecall × scale)
    rew_scale_success    = 10.0   # bonus al alcanzar f1_success_threshold
    rew_scale_efficiency =  5.0   # bonus adicional escalado por pasos restantes
    rew_scale_timeout    = -2.0   # penalidad si agota max_movements sin éxito
    # legacy (mantenidos para no romper código existente)
    rew_scale_points  = 0.0
    rew_scale_classes = 0.0
    rew_scale_terminated = 0.0
