"""
Ground-truth occupancy scan — basado en NbvPpoEnv.

Instancia el mismo entorno del training (1 env), reemplaza las posiciones
aleatorias del cilindro por un grid uniforme N_THETA × N_Z, visita cada
posición, acumula los hits LiDAR y guarda un voxel grid de ocupación puro
(sin semántica) como referencia para comparar el octree de entrenamiento.

Formato de salida (data/ground_truth.npz):
  voxels     (M, 3) int32   — índices de voxel en el grid
  origin     (3,)   float32 — esquina inferior del grid (metros)
  resolution float32        — tamaño de voxel (metros)

Comparación:
  gt  = np.load('data/ground_truth.npz')
  gt_set  = set(map(tuple, gt['voxels']))
  tr_set  = set(map(tuple, training_voxels))
  recall    = len(gt_set & tr_set) / len(gt_set)
  iou       = len(gt_set & tr_set) / len(gt_set | tr_set)

Uso:
  cd ~/NBV/NBV_PPO
  python notebooks/scan_ground_truth.py --headless --enable_cameras
  python notebooks/scan_ground_truth.py --headless --enable_cameras --n_theta 72 --n_z 15
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Ground-truth LiDAR scan")
parser.add_argument("--out",        default="data/ground_truth.npz")
parser.add_argument("--resolution", type=float, default=0.05)
parser.add_argument("--n_theta",    type=int,   default=36,
                    help="Posiciones angulares uniformes (default 36 → cada 10°)")
parser.add_argument("--n_z",        type=int,   default=10,
                    help="Alturas uniformes en el cilindro")
parser.add_argument("--steps_per_pos", type=int, default=10,
                    help="Pasos de sim por posición (deja actualizar el LiDAR)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ── imports post-launch ───────────────────────────────────────────────────────
import os
import torch
import numpy as np

import gymnasium as gym
import NBV_PPO.tasks  # noqa: registra el task

from NBV_PPO.tasks.direct.nbv_ppo.nbv_ppo_env_cfg import NbvPpoEnvCfg
from NBV_PPO.tasks.direct.nbv_ppo.nbv_ppo_env    import NbvPpoEnv

# ── parámetros ────────────────────────────────────────────────────────────────
RESOLUTION   = args.resolution
N_THETA      = args.n_theta
N_Z          = args.n_z
STEPS_PER    = args.steps_per_pos
OUT_PATH     = os.path.expanduser(
    args.out if os.path.isabs(args.out)
    else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      args.out)
)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)


def _voxelize(hits: np.ndarray, resolution: float):
    if len(hits) == 0:
        return np.empty((0, 3), dtype=np.int32), np.zeros(3, dtype=np.float32)
    origin  = hits.min(axis=0) - resolution
    indices = np.floor((hits - origin) / resolution).astype(np.int32)
    unique  = np.unique(indices, axis=0)
    return unique, origin.astype(np.float32)


def main():
    # ── crear entorno con 1 env ───────────────────────────────────────────────
    cfg = NbvPpoEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.replicate_physics = False

    env = gym.make("Template-Nbv-Ppo-Direct-v0", cfg=cfg)
    env.reset()

    inner: NbvPpoEnv = env.unwrapped

    # ── reemplazar posiciones aleatorias con grid uniforme ────────────────────
    radius = inner.cfg.nbv_cylinder_radius
    height = inner.cfg.nbv_cylinder_height
    offset = inner._plant_offset

    thetas = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    zs     = np.linspace(0.1, height, N_Z)

    uniform_positions = []
    for theta in thetas:
        for z in zs:
            pos = np.array([
                radius * np.cos(theta) + offset[0],
                radius * np.sin(theta) + offset[1],
                z                      + offset[2],
            ], dtype=np.float32)
            uniform_positions.append(pos)

    N_POS = len(uniform_positions)
    print(f"\n[GT] {N_POS} posiciones ({N_THETA} ángulos × {N_Z} alturas)")
    print(f"[GT] Resolución: {RESOLUTION} m  |  Guardando en: {OUT_PATH}\n")

    all_hits = []
    origin_w = inner.scene.env_origins[0].cpu().numpy()   # offset del env_0

    for i, pos_local in enumerate(uniform_positions):
        world_pos = pos_local + origin_w
        plant_w   = inner._plant_pos_w[0].cpu().numpy()
        direction = plant_w - world_pos
        quat      = inner._compute_look_at_quat(direction)

        pos_t  = torch.tensor(world_pos, dtype=torch.float32).unsqueeze(0)
        quat_t = torch.tensor(quat,      dtype=torch.float32).unsqueeze(0)

        # Mover LiDAR usando el mismo mecanismo que _apply_action
        inner._lidar_xforms[0].set_world_poses(positions=pos_t, orientations=quat_t)
        inner._intended_lidar_pos_w[0]  = world_pos
        inner._intended_lidar_quat_w[0] = quat

        # Pasos de simulación para que el sensor actualice
        for _ in range(STEPS_PER):
            inner.sim.step()
            inner.lidar.update(inner.sim.get_physics_dt())

        hits_w  = inner.lidar.data.ray_hits_w   # (1, N_rays, 3)
        hits_np = hits_w[0].cpu().numpy()
        valid   = np.isfinite(hits_np).all(axis=1)
        all_hits.append(hits_np[valid])

        pct = 100 * (i + 1) / N_POS
        print(f"\r[GT] {i+1:4d}/{N_POS}  ({pct:.0f}%)  hits={valid.sum()}", end="", flush=True)

    print()

    # ── voxelización y guardado ───────────────────────────────────────────────
    cloud  = np.concatenate(all_hits, axis=0)
    print(f"[GT] Total hits acumulados: {len(cloud)}")

    voxels, vox_origin = _voxelize(cloud, RESOLUTION)
    print(f"[GT] Voxels únicos: {len(voxels)}")

    np.savez(OUT_PATH,
             voxels=voxels,
             origin=vox_origin,
             resolution=np.float32(RESOLUTION))

    print(f"[GT] Guardado → {OUT_PATH}")
    print(f"     origin={vox_origin.round(3)}  shape={voxels.shape}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
