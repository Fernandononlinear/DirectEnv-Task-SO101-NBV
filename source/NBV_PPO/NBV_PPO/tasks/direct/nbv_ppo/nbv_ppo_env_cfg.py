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




SO101_Cfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path="/home/fondecyt/Documents/Brazos-so101-isaacsim/Brazo_solo_test1.usd"),
        actuators={"arm_actuator": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=400.0, damping=10.0)},
    )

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
            scale=[0.1, 0.1, 0.1],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, -0.35, 0.0),     
            rot=(1.0, 0.0, 0.0, 0.0)  
        ),        
    )


MultiMeshRayCasterSensor = MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/Wrist_Pitch_Roll",
        mesh_prim_paths=["/World/envs/env_.*/Maiz"],
        update_period=0.02,
        max_distance=10.0, 
        pattern_cfg=LidarPatternCfg(
            channels=144, 
            vertical_fov_range=(-45, 45.0), 
            horizontal_res=0.625, 
            horizontal_fov_range=(-60.0, 60.0),
        ),
        offset=RayCasterCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0), 
            rot=(0.7071, 0.0 , 0.0, -0.7071) # Levantamos la mirada
        ),
        debug_vis=False,
    )



@configclass
class NbvPpoEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 6
    episode_length_s = 5.0
    # - spaces definition
    action_space = 6 # son las fuerzas aplicadas al brazo de 5dof 
    observation_space = 6 # aqui lo que deberia ver el brazo, que es la posicion del brazo y lo visto por el LiDAR
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s)
    robot_cfg: ArticulationCfg = SO101_Cfg

    maiz_cfg: RigidObjectCfg = maiz

    # sensor(s)
    sensor_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterSensor

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=100, env_spacing=4.0, replicate_physics=True)

    # custom parameters/scales
    # - controllable joint
    
    #son todos los joints del brazo, pero se pueden especificar solo algunos si se quisiera
    # - action scale
    action_scale = 50.0  # [N]
    # - reward scales
    rew_scale_alive = 1.0
    rew_scale_terminated = -2.0
    rew_num_points = 1.0

    # - reset states/conditions
    find_majority_points = 0.7  
    