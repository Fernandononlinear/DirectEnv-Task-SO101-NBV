"""
Ground-truth occupancy scan — Isaac Lab standalone script.

Visita N_THETA × N_Z posiciones uniformes en el cilindro alrededor de la
planta, acumula todos los hits LiDAR y guarda un voxel grid de ocupación
puro (sin semántica) como referencia para comparar contra el octree de
entrenamiento.

Formato de salida (ground_truth.npz):
  voxels     (M, 3) int32   — índices de voxel en el grid
  origin     (3,)   float32 — esquina inferior del grid (metros)
  resolution float32        — tamaño de voxel (metros)

Comparación con el octree de training:
  gt_set  = set(map(tuple, gt['voxels']))
  tr_set  = set(map(tuple, training_voxels))   # extraídos con el mismo esquema
  recall    = len(gt_set & tr_set) / len(gt_set)
  precision = len(gt_set & tr_set) / len(tr_set)
  iou       = len(gt_set & tr_set) / len(gt_set | tr_set)

Uso:
  cd ~/NBV/NBV_PPO
  python notebooks/scan_ground_truth.py --headless
  python notebooks/scan_ground_truth.py --headless --out data/ground_truth.npz
  python notebooks/scan_ground_truth.py --headless --n_theta 72 --n_z 15
"""

import argparse
import os
import sys

# ── Isaac Lab app launcher (must be first) ────────────────────────────────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="data/ground_truth.npz",
                    help="Ruta de salida del archivo .npz")
parser.add_argument("--resolution", type=float, default=0.05,
                    help="Resolución del voxel grid en metros (default 0.05)")
parser.add_argument("--n_theta", type=int, default=36,
                    help="Posiciones angulares uniformes (default 36 → cada 10°)")
parser.add_argument("--n_z", type=int, default=10,
                    help="Alturas uniformes (default 10)")
parser.add_argument("--steps_per_pos", type=int, default=8,
                    help="Pasos de simulación por posición (default 8, ~33ms a 240Hz)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ── imports post-launch ───────────────────────────────────────────────────────
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.sensors.ray_caster import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import LidarPatternCfg
from isaaclab.sensors.ray_caster import RayCasterCfg
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.utils.math import quat_from_euler_xyz
import isaaclab.sim.utils.prims as prim_utils
from isaacsim.core.prims import XFormPrim

# ── parámetros de la escena (deben coincidir con nbv_ppo_env_cfg.py) ──────────
PLANT_USD   = "/home/fondecyt/Documents/Modelos_isaaclab/maize_corn_plant.usd"
PLANT_POS   = np.array([0.0, 3.5, 0.0], dtype=np.float32)   # _plant_offset
PLANT_ROT   = (0.7071, 0.7071, 0.0, 0.0)                    # wxyz inicial

CYLINDER_R  = 2.0    # metros
CYLINDER_H  = 2.5    # metros
RESOLUTION  = args.resolution
N_THETA     = args.n_theta
N_Z         = args.n_z
STEPS_PER   = args.steps_per_pos

OUT_PATH    = os.path.expanduser(
    args.out if os.path.isabs(args.out) else
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.out)
)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)


def _compute_look_at_quat(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Quaternion (wxyz) que rota +X hacia (target - pos)."""
    direction = target - pos
    direction /= np.linalg.norm(direction) + 1e-8
    forward = np.array([1.0, 0.0, 0.0])
    cross = np.cross(forward, direction)
    dot   = float(np.dot(forward, direction))
    cross_norm = np.linalg.norm(cross)
    if cross_norm < 1e-6:
        if dot > 0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    axis  = cross / cross_norm
    angle = float(np.arctan2(cross_norm, dot))
    s = np.sin(angle / 2.0)
    return np.array([np.cos(angle / 2.0),
                     axis[0] * s, axis[1] * s, axis[2] * s],
                    dtype=np.float32)


def _voxelize(hits: np.ndarray, resolution: float):
    """Convierte hits (N,3) a índices de voxel únicos (M,3) int32 + origin."""
    if len(hits) == 0:
        return np.empty((0, 3), dtype=np.int32), np.zeros(3, dtype=np.float32)
    origin = hits.min(axis=0) - resolution          # padding de un voxel
    indices = np.floor((hits - origin) / resolution).astype(np.int32)
    unique  = np.unique(indices, axis=0)
    return unique, origin.astype(np.float32)


def main():
    # ── simulación ────────────────────────────────────────────────────────────
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 240, render_interval=1)
    sim     = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[6, 0, 4], target=[0, 3.5, 0])

    # ── escena ────────────────────────────────────────────────────────────────
    sim_utils.spawn_ground_plane("/World/ground",
                                 sim_utils.GroundPlaneCfg(color=(0.0, 0.0, 0.0)))
    light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light.func("/World/Light", light)

    # planta
    plant_cfg = RigidObjectCfg(
        prim_path="/World/Maiz",
        spawn=sim_utils.UsdFileCfg(
            usd_path=PLANT_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True, kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(PLANT_POS), rot=PLANT_ROT),
    )
    plant = RigidObject(plant_cfg)

    # El prim del LiDAR debe existir antes de instanciar el sensor
    prim_utils.create_prim("/World/Lidar", prim_type="Xform",
                           translation=tuple(PLANT_POS + np.array([CYLINDER_R, 0, CYLINDER_H/2])))

    # LiDAR
    lidar_cfg = MultiMeshRayCasterCfg(
        prim_path="/World/Lidar",
        mesh_prim_paths=["/World/Maiz"],
        update_period=0.0,           # actualiza en cada step
        max_distance=10.0,
        pattern_cfg=LidarPatternCfg(
            channels=70,
            vertical_fov_range=(-45.0, 45.0),
            horizontal_res=0.625,
            horizontal_fov_range=(-180.0, 180.0),
        ),
        offset=RayCasterCfg.OffsetCfg(pos=(0, 0, 0), rot=(1, 0, 0, 0)),
        debug_vis=False,
    )
    lidar = MultiMeshRayCaster(lidar_cfg)

    sim.reset()
    plant.reset()

    # ── posiciones uniformes en el cilindro ───────────────────────────────────
    thetas = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    zs     = np.linspace(0.1, CYLINDER_H, N_Z)              # evitar z=0 (suelo)
    positions = []
    for theta in thetas:
        for z in zs:
            pos = np.array([
                CYLINDER_R * np.cos(theta) + PLANT_POS[0],
                CYLINDER_R * np.sin(theta) + PLANT_POS[1],
                z           + PLANT_POS[2],
            ], dtype=np.float32)
            positions.append(pos)
    N_POS = len(positions)
    print(f"\n[GT] {N_POS} posiciones ({N_THETA} ángulos × {N_Z} alturas)")
    print(f"[GT] Resolución: {RESOLUTION} m  |  Guardando en: {OUT_PATH}\n")

    lidar_prim = XFormPrim("/World/Lidar")
    all_hits   = []

    for i, pos in enumerate(positions):
        quat = _compute_look_at_quat(pos, PLANT_POS)         # wxyz

        # Teleportar LiDAR
        lidar_prim.set_world_poses(
            positions=torch.tensor(pos, dtype=torch.float32).unsqueeze(0),
            orientations=torch.tensor(quat, dtype=torch.float32).unsqueeze(0),
        )

        # Paso de simulación para actualizar el sensor
        for _ in range(STEPS_PER):
            sim.step()
            lidar.update(sim.get_physics_dt())

        hits_w    = lidar.data.pos_w          # (1, N_rays, 3)
        hits_np   = hits_w[0].cpu().numpy()  # (N_rays, 3)
        valid     = np.isfinite(hits_np).all(axis=1)
        all_hits.append(hits_np[valid])

        pct = 100 * (i + 1) / N_POS
        print(f"\r[GT] {i+1:4d}/{N_POS}  ({pct:.0f}%)  hits={valid.sum()}", end="", flush=True)

    print()

    # ── voxelización ─────────────────────────────────────────────────────────
    cloud   = np.concatenate(all_hits, axis=0)
    print(f"[GT] Total hits acumulados: {len(cloud)}")

    voxels, origin = _voxelize(cloud, RESOLUTION)
    print(f"[GT] Voxels únicos: {len(voxels)}")

    np.savez(OUT_PATH,
             voxels=voxels,
             origin=origin,
             resolution=np.float32(RESOLUTION))

    print(f"[GT] Guardado → {OUT_PATH}")
    print(f"     origin={origin.round(3)}  shape={voxels.shape}")

    simulation_app.close()


if __name__ == "__main__":
    main()
