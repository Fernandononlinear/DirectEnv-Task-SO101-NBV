# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import os as _os

import gymnasium as _gym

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


# ── Rutas configurables por entorno ─────────────────────────────────────────
# Los assets pesados (USD del maíz, dataset procedural) no caben en el repo.
# Se resuelven por variable de entorno para que otra instalación no tenga que
# editar este fichero. Los defaults apuntan al layout usado en los experimentos.
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 6))

NBV_MAIZE_USD = _os.environ.get(
    "NBV_MAIZE_USD",
    _os.path.expanduser("~/Documents/Modelos_isaaclab/maize_corn_plant.usd"),
)
"""USD de la planta de maíz de referencia. Ver docs/ASSETS.md."""

NBV_GT_CLOUD = _os.environ.get(
    "NBV_GT_CLOUD", _os.path.join(_REPO_ROOT, "data", "ground_truth_cloud.npy")
)
"""Nube ground-truth para la métrica de cobertura (versionada en data/)."""

NBV_MAIZE_DATASET = _os.environ.get(
    "NBV_MAIZE_DATASET", _os.path.expanduser("~/maize_dataset_100")
)
"""Dataset de 100 plantas procedurales para domain randomization."""


maiz = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Maiz",
    spawn=sim_utils.UsdFileCfg(
        usd_path=NBV_MAIZE_USD,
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
    update_period=0.0,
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
    action_space = 432
    # 432 candidates × 7 semantic channels (6 PTv3 classes + others) + 432 visited mask
    observation_space = 3456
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
    # Cada env tiene su propio octree semántico (semantic_octomap_i) y su propio
    # tópico /nbv/semantic_pointcloud_i → obs coherentes con las acciones de cada env.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4, env_spacing=12.0, replicate_physics=True)

    # NBV cylinder parameters  (v2: alturas extendidas a 3.5 m para vistas cenitales)
    nbv_cylinder_radius = 2.0
    nbv_cylinder_height = 3.5   # v1=2.5; ahora supera el ápice del maíz (~2.6 m)
    nbv_cylinder_zmin   = 0.1   # altura mínima de la grilla (deploy: ~0.02 m)
    nbv_cylinder_arc    = 6.283185307179586  # arco azimutal (rad). 2π = cilindro completo;
                                # despliegue = π (semicilindro frontal alcanzable por el SO-ARM100)
    nbv_n_heights = 12          # v1=10; 2 alturas adicionales para vistas cenitales
    nbv_n_positions = 432       # 36 ángulos × 12 alturas

    # Algorithm identifier (set by train.py to "PPO"/"DDPG"/"DDQN")
    algo_name: str = "PPO"

    # Ground-truth coverage — point cloud based (estándar de literatura NBV)
    gt_cloud_path        = NBV_GT_CLOUD
    coverage_delta       = 0.02   # umbral δ en metros (coincide con ρ del GT deduplicado)
    f1_success_threshold = 0.97   # episodio exitoso al alcanzar 97% coverage

    # ── Domain Randomization ──────────────────────────────────────────────── #
    use_domain_randomization: bool = False
    """Randomiza la planta en cada episodio entre 100 modelos procedurales."""
    dataset_path: str            = NBV_MAIZE_DATASET
    """Carpeta con maize_XXXX.usd y maize_XXXX_gt.npy (100 plantas)."""
    plant_yaw_randomization: bool = False
    """Aplica yaw aleatorio [0, 2π) a la planta activa en cada reset."""
    dr_voxel_size: float         = 0.02
    """Voxel size (m) para deduplicar GT clouds del dataset (= coverage_delta)."""

    # ── Escala de despliegue (sim2real: planta ~20 cm, cilindro SO-ARM100) ── #
    deploy_scale: float          = 1.0
    """Factor de escala global sim→despliegue. 1.0 = escala de sim (planta ~3 m);
    ~0.063 lleva la planta a ~20 cm para igualar el workspace real del SO-ARM100.
    El scale del USD es uniforme (misma morfología): NO hay que regenerar el dataset."""
    gt_scale: float              = 1.0
    """Factor por el que se multiplican las nubes GT del dataset al cargarlas.
    Los .npy están en metros reales (~3 m); debe coincidir con deploy_scale para
    que la cobertura se compute a la misma escala que la planta escalada."""

    # ── Sim2Real: FOV del sensor real (Seyond Hummingbird D1) ─────────────── #
    use_realistic_fov: bool = False
    """Si True, recorta el FOV del raycaster para igualar al Seyond Hummingbird D1
    (flash LiDAR real a desplegar): 140° H × 100° V. Default False = 360°×90°
    histórico (PPOv1-5). Activar para A/B test sim2real (--realistic-fov).
    Motivo: con 360° una sola pose ve toda la planta → advantages≈0; a 140° la
    selección de vista importa. Ver memoria project_lidar_sim_real_mismatch."""
    realistic_horizontal_fov_range = (-70.0, 70.0)   # 140° H — Hummingbird D1
    realistic_vertical_fov_range   = (-50.0, 50.0)   # 100° V — Hummingbird D1
    realistic_horizontal_res       = 0.55            # 0.55° — Hummingbird D1
    # max_distance se deja en 10 m (el D1 ve 0.01–50 m; el real es más generoso).

    def apply_realistic_fov(self):
        """Recorta el FOV del raycaster al del Hummingbird D1 si use_realistic_fov.
        Idempotente: seguro llamarlo desde __post_init__ y/o desde train.py tras
        fijar el flag por CLI."""
        if self.use_realistic_fov:
            self.sensor_cfg.pattern_cfg.horizontal_fov_range = self.realistic_horizontal_fov_range
            self.sensor_cfg.pattern_cfg.vertical_fov_range   = self.realistic_vertical_fov_range
            self.sensor_cfg.pattern_cfg.horizontal_res       = self.realistic_horizontal_res

    def apply_deploy_scale(self, s: float):
        """Escala coherente sim→despliegue (planta, cilindro, GT, cobertura, voxel).

        Con s≈0.063 la planta pasa de ~3 m a ~20 cm, y el cilindro de viewpoints se
        fija a la geometría ALCANZABLE del SO-ARM100 (radio ~0.35 m, alturas ~0.02–0.25 m),
        NO a un reescalado geométrico del cilindro de sim. Así la política aprende el
        ratio radio/planta real del robot y transfiere sin readaptación de escala.
        El dataset NO se regenera: el scale del USD (uniforme) es la misma morfología."""
        self.deploy_scale = s
        self.gt_scale      = s
        self.maiz_cfg.spawn.scale = [s, s, s]
        # Geometría real del workspace SO-ARM100 (no proporcional al cilindro de sim).
        self.nbv_cylinder_radius = 0.35
        self.nbv_cylinder_height = 0.25
        self.nbv_cylinder_zmin   = 0.02
        # Semicilindro: el brazo solo alcanza el hemisferio frontal, no orbita 360°.
        # Se mantienen las 432 posiciones (obs/acción intactos), redistribuidas sobre
        # 180° → muestreo angular más denso (36 ángulos × 5° × 12 alturas).
        self.nbv_cylinder_arc    = 3.141592653589793
        self.sensor_cfg.max_distance = 2.0    # el cilindro de 0.35 m cabe holgado
        # Cobertura y voxel ANCLADOS a la resolución física del sensor/octree de
        # despliegue (~3 mm = footprint del LiDAR a 0.35 m ≈ resolución del octree).
        # NO se escala δ por debajo de eso (ej. 0.02×s=1.26 mm sería sub-resolución
        # física: exigiría cobertura inalcanzable y rompería views_to_80). La dificultad
        # realista la aporta el semicilindro (workspace alcanzable), no un δ irreal.
        self.coverage_delta = 0.003
        self.dr_voxel_size  = 0.003

    def __post_init__(self):
        _super = getattr(super(), "__post_init__", None)
        if callable(_super):
            _super()
        # Si el flag viene activo por default (ej. subclase PPOv6), aplicar aquí.
        self.apply_realistic_fov()

    # Milestones intermedios (bonus único por episodio, guían hacia 97%)
    milestone_thresholds = [0.80, 0.85, 0.90, 0.95]
    rew_scale_milestone  = 2.0    # bonus por cada hito alcanzado

    # reward scales
    rew_scale_alive      = -0.05  # penalidad por paso (incentiva eficiencia)
    rew_scale_coverage   =  3.0   # Δcoverage × scale (señal principal)
    rew_scale_frontier   =  0.5   # bonus por reducir incertidumbre del octree
    rew_scale_success    = 10.0   # bonus al alcanzar f1_success_threshold (0.97)
    rew_scale_efficiency =  8.0   # bonus escalado por pasos restantes (incentiva velocidad)
    rew_scale_timeout    = -2.0   # penalidad si agota max_movements sin éxito
    rew_scale_revisit    = -1.0   # penalidad por visitar una posición ya visitada este episodio

    # ── PPOv7: reward shaping de IG marginal ──────────────────────────────── #
    # Ataca el cuello de botella real (advantages chicos, std congelada en PPOv3-v6):
    # penaliza vistas de bajo information-gain para que elegir una vista informativa
    # sea ESTRICTAMENTE mejor que una pobre → aparece variance en los advantages.
    # Default False = reward histórico (totalmente revertible). Activar con --marginal-ig.
    use_marginal_ig_reward: bool = False
    ig_low_threshold: float = 0.02   # Δcoverage bajo el cual la vista se considera "pobre"
    rew_scale_low_ig: float = -1.5   # penalización, escalada por el déficit (0 en el umbral, máx si Δ=0)

    # legacy (mantenidos para no romper código existente)
    rew_scale_points  = 0.0
    rew_scale_classes = 0.0
    rew_scale_terminated = 0.0


@configclass
class NbvDdqnEnvCfg(NbvPpoEnvCfg):
    """DDQN variant: discrete action space (selects one of 432 candidates directly)."""
    action_space = _gym.spaces.Discrete(432)


@configclass
class NbvPpoCatEnvCfg(NbvPpoEnvCfg):
    """PPOv9 — política Categórica: action space DISCRETO (elige 1 de 432 candidatos).

    Corrige el mismatch de parametrización de PPOv1-8: allí la política era una
    Gaussiana continua de 432-D + argmax (el argmax aplana el gradiente y
    desacopla la std → congelada en 1.000 desde PPOv3). Con Discrete(432) +
    CategoricalMixin la política produce directamente P(candidato) (softmax) y la
    exploración se controla por la ENTROPÍA de esa categórica (bien comportada),
    no por una std fantasma. Hereda todo lo demás de NbvPpoEnvCfg (obs 3456,
    rewards, DR, FOV realista, marginal-IG, radio). Ver bitácora sección 11-12."""
    action_space = _gym.spaces.Discrete(432)
