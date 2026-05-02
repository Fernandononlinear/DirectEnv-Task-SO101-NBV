# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause



from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_angle_axis
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import LidarPatternCfg
import torch




SO101_Cfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path="/home/fondecyt/Documents/Brazos-so101-isaacsim/Brazo_solo_test1.usd"),
        actuators={"arm_actuator": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=400.0, damping=10.0)},
    )

SO101_Cfg = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UrdfFileCfg(
        fix_base=True,
        replace_cylinders_with_capsules=True,
        asset_path="/home/fondecyt/Documents/SO-ARM100/Simulation/SO101/so101_new_calib.urdf",
        activate_contact_sensors=False, # set as false while waiting for capsule implementation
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
            "shoulder_pan": 0.0,
            "shoulder_lift": -1.57,
            "elbow_flex": 1.57,
            "wrist_flex": -1.0,
            "wrist_roll": 1.57,
            "gripper": 0.0,
        },
        # Set initial joint velocities to zero
        joint_vel={".*": 0.0},
    ),
    actuators={
        # Shoulder Pan      moves: ALL masses                   (~0.8kg total)
        # Shoulder Lift     moves: Everything except base       (~0.65kg)
        # Elbow             moves: Lower arm, wrist, gripper    (~0.38kg)
        # Wrist Pitch       moves: Wrist and gripper            (~0.24kg)
        # Wrist Roll        moves: Gripper assembly             (~0.14kg)
        # Jaw               moves: Only moving jaw              (~0.034kg)
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_.*", "elbow_flex", "wrist_.*"],
            effort_limit_sim=1.9,
            velocity_limit_sim=1.5,
            stiffness={
                "shoulder_pan": 200.0,  # Highest - moves all mass
                "shoulder_lift": 170.0,  # Slightly less than rotation
                "elbow_flex": 120.0,  # Reduced based on less mass
                "wrist_flex": 80.0,  # Reduced for less mass
                "wrist_roll": 50.0,  # Low mass to move
            },
            damping={
                "shoulder_pan": 80.0,
                "shoulder_lift": 65.0,
                "elbow_flex": 45.0,
                "wrist_flex": 30.0,
                "wrist_roll": 20.0,
            },
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            effort_limit_sim=2.5,  # Increased from 1.9 to 2.5 for stronger grip
            velocity_limit_sim=1.5,
            stiffness=60.0,  # Increased from 25.0 to 60.0 for more reliable closing
            damping=20.0,  # Increased from 10.0 to 20.0 for stability
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of SO-ARM robot arm."""

maiz = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Maiz",  # <-- ¡Clave para que se clone en cada entorno!
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/fondecyt/Documents/Modelos_isaaclab/Cornmodel_lowpoly.usd", 
            # Lo hacemos rígido pero cinemático (no le afecta la gravedad, pero podemos moverlo y leer su posición)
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
            rot=(0.7071, 0.0 , 0.7071, 0.0) # Levantamos la mirada
        ),
        debug_vis=True,
    )



@configclass
class NbvPpoEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2 # controlamos cada cuántos pasos de simulación se ejecuta el loop de RL (acción, observación, reward)
    episode_length_s = 5.0
    max_movements = 25

    TARGET_PRIM_PATH = "/World/envs/env_0/base_link"  # Ruta del prim que contiene la articulación o links a publicar en el TF (puede usar comodines como env_.* para aplicar a todos los entornos)
    PARENT_PRIM_PATH = "/World"


    # - spaces definition
    action_space = 6 # son las fuerzas aplicadas al brazo de 5dof 
    observation_space = 13446# joints(6) + seg_lidar(13440) + esdf_3d(64000) = 77446
    state_space = 0

    #poinnet parameters
    num_classes = 11
    num_points_lidar = 144

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 240, render_interval=decimation)

    # robot(s)
    robot_cfg: ArticulationCfg = SO101_Cfg
    maiz_cfg: RigidObjectCfg = maiz

    # sensor(s)
    sensor_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterSensor

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=6, env_spacing=4.0, replicate_physics=True)

    #parameters for space 
    radius = 0.5
    height = 1.0

    # custom parameters/scales
    # - controllable joint
    
    #son todos los joints del brazo, pero se pueden especificar solo algunos si se quisiera
    # - action scale
    action_scale = 100.0  # [N]
    # - reward scales
    rew_scale_alive = 1.0
    rew_scale_terminated = -2.0
    rew_num_points = 1.0

    # - reset states/conditions
    find_majority_points = 0.7  
    