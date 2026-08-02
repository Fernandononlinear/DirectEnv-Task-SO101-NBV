#!/usr/bin/env python3
"""
Genera una nube de puntos GT densa del maíz.

Estrategia 1 (preferida): Extraer malla del USD y muestrear ~20k puntos
Estrategia 2 (fallback):  Reconstrucción Poisson del GT existente (5,589 pts)

El GT resultante se guarda en el frame de simulación (world frame, env-0):
  - Centro planta: (0, 3.5, 0) m
  - Orientación: 90° alrededor del eje X (cuaternión 0.7071, 0.7071, 0, 0)

Uso:
    python scripts/generate_gt_cloud.py
    python scripts/generate_gt_cloud.py --n_points 20000 --output data/ground_truth_cloud_v2.npy

Dependencias:
    pip install open3d numpy
    pip install pxr  (solo para estrategia 1 — opcional)
"""

import argparse
import os
import shutil
import numpy as np

USD_PATH = os.environ.get("NBV_MAIZE_USD", os.path.expanduser("~/Documents/Modelos_isaaclab/maize_corn_plant.usd"))
PLANT_OFFSET = np.array([0.0, 3.5, 0.0], dtype=np.float64)  # traslación al frame sim

# Rotación: cuaternión (w=0.7071, x=0.7071, y=0, z=0) = 90° alrededor del eje X
# Convierte modelo Y-up a simulación Z-up
ROT_90X = np.array([
    [1,  0,  0],
    [0,  0, -1],
    [0,  1,  0],
], dtype=np.float64)


def apply_sim_transform(pts: np.ndarray) -> np.ndarray:
    """Aplica rotación 90°X + traslación al frame de simulación."""
    return (ROT_90X @ pts.astype(np.float64).T).T + PLANT_OFFSET


def try_usd_strategy(usd_path: str, n_points: int):
    """Extrae malla 3D del USD usando pxr y Open3D, luego muestrea puntos."""
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        print("  [USD] pxr no disponible (pip install pxr). Saltando estrategia 1.")
        return None

    try:
        import open3d as o3d
    except ImportError:
        print("  [USD] open3d no disponible. Saltando estrategia 1.")
        return None

    try:
        stage = Usd.Stage.Open(usd_path)
        all_verts = []
        all_tris = []
        vert_offset = 0

        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh_prim = UsdGeom.Mesh(prim)
            pts_attr = mesh_prim.GetPointsAttr().Get()
            idx_attr = mesh_prim.GetFaceVertexIndicesAttr().Get()
            cnt_attr = mesh_prim.GetFaceVertexCountsAttr().Get()
            if pts_attr is None or len(pts_attr) == 0:
                continue

            verts = np.array(pts_attr, dtype=np.float64)
            indices = np.array(idx_attr, dtype=np.int32)
            counts = np.array(cnt_attr, dtype=np.int32)

            all_verts.append(verts)
            i = 0
            for cnt in counts:
                face = indices[i:i + cnt] + vert_offset
                for j in range(1, cnt - 1):
                    all_tris.append([face[0], face[j], face[j + 1]])
                i += cnt
            vert_offset += len(verts)

        if not all_verts:
            print("  [USD] No se encontraron mallas en el USD.")
            return None

        vertices = np.vstack(all_verts)
        triangles = np.array(all_tris, dtype=np.int32)
        print(f"  [USD] Malla: {len(vertices)} vértices, {len(triangles)} triángulos")

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.compute_vertex_normals()

        pcd = mesh.sample_points_uniformly(n_points)
        pts = np.asarray(pcd.points, dtype=np.float32)
        print(f"  [USD] Muestreados {len(pts)} puntos de la malla")
        return pts

    except Exception as e:
        print(f"  [USD] Error: {e}")
        return None


def poisson_strategy(gt_existing_path: str, n_points: int):
    """Densifica el GT existente con reconstrucción de superficie Poisson (requiere open3d)."""
    try:
        import open3d as o3d
    except ImportError:
        raise RuntimeError("open3d no disponible")

    gt = np.load(gt_existing_path).astype(np.float64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(gt)

    print(f"  [Poisson] GT base: {len(gt)} puntos")
    print("  [Poisson] Estimando normales...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(30)

    print("  [Poisson] Reconstrucción de superficie (depth=8)...")
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=8, width=0, scale=1.1, linear_fit=False
    )

    pts_arr = np.asarray(pcd.points)
    bbox = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=pts_arr.min(0) - 0.05,
        max_bound=pts_arr.max(0) + 0.05,
    )
    mesh = mesh.crop(bbox)

    pcd_new = mesh.sample_points_uniformly(n_points)
    pts = np.asarray(pcd_new.points, dtype=np.float32)
    print(f"  [Poisson] Generados {len(pts)} puntos desde malla reconstruida")
    return pts


def scipy_densify_strategy(gt_existing_path: str, n_points: int, noise_sigma: float = 0.005):
    """
    Densifica el GT existente con interpolación scipy (sin open3d).

    Genera puntos adicionales cerca de los existentes con ruido gaussiano pequeño.
    Preserva la distribución de la nube original pero aumenta densidad.
    """
    from scipy.spatial import KDTree

    gt = np.load(gt_existing_path).astype(np.float32)
    n_existing = len(gt)
    n_new = n_points - n_existing
    print(f"  [scipy] GT base: {n_existing} puntos → target {n_points}")

    if n_new <= 0:
        print("  [scipy] El GT ya tiene suficientes puntos.")
        return gt.copy()

    # Resamplear con reemplazo y agregar ruido Gaussiano pequeño
    indices = np.random.choice(n_existing, size=n_new, replace=True)
    noise = np.random.normal(0, noise_sigma, (n_new, 3)).astype(np.float32)
    new_pts = gt[indices] + noise

    # Quitar outliers: eliminar puntos fuera de la bounding box del GT con margen
    margin = 0.05
    lo = gt.min(0) - margin
    hi = gt.max(0) + margin
    valid = np.all((new_pts >= lo) & (new_pts <= hi), axis=1)
    new_pts = new_pts[valid]

    result = np.vstack([gt, new_pts]).astype(np.float32)
    print(f"  [scipy] Generados {len(new_pts)} puntos nuevos → total {len(result)}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_points", type=int, default=20000)
    parser.add_argument("--usd", default=USD_PATH)
    parser.add_argument("--gt_existing", default="data/ground_truth_cloud.npy")
    parser.add_argument("--output", default="data/ground_truth_cloud_v2.npy")
    parser.add_argument("--backup", default="data/ground_truth_cloud_v1_backup.npy")
    parser.add_argument("--apply_transform", action="store_true",
                        help="Aplicar rotación 90°X + traslación (solo si USD está en frame local)")
    args = parser.parse_args()

    print(f"=== Generando GT cloud con ~{args.n_points} puntos ===")

    # Backup del GT existente
    if os.path.exists(args.gt_existing) and not os.path.exists(args.backup):
        shutil.copy2(args.gt_existing, args.backup)
        print(f"Backup: {args.backup}")

    gt_existing = np.load(args.gt_existing).astype(np.float32)
    print(f"\nGT existente: {len(gt_existing)} puntos")
    for i, ax in enumerate("XYZ"):
        print(f"  {ax}: [{gt_existing[:,i].min():.3f}, {gt_existing[:,i].max():.3f}]")

    pts = None

    # Estrategia 1: USD
    if os.path.exists(args.usd):
        print(f"\nEstrategia 1: Extracción desde malla USD ({args.usd})...")
        pts = try_usd_strategy(args.usd, args.n_points)
        if pts is not None and args.apply_transform:
            print("  Aplicando transformación al frame de simulación...")
            pts = apply_sim_transform(pts).astype(np.float32)

    # Estrategia 2: Poisson (requiere open3d)
    if pts is None:
        print(f"\nEstrategia 2: Densificación Poisson del GT existente...")
        try:
            pts = poisson_strategy(args.gt_existing, args.n_points)
        except RuntimeError as e:
            print(f"  {e} — saltando.")
            pts = None

    # Estrategia 3: scipy densification (no requiere open3d)
    if pts is None:
        print(f"\nEstrategia 3: Densificación scipy (ruido gaussiano sobre GT existente)...")
        pts = scipy_densify_strategy(args.gt_existing, args.n_points)

    print(f"\nNuevo GT cloud: {len(pts)} puntos")
    for i, ax in enumerate("XYZ"):
        print(f"  {ax}: [{pts[:,i].min():.3f}, {pts[:,i].max():.3f}]")

    # Verificar alineación: los centros deben ser similares
    old_center = gt_existing.mean(0)
    new_center = pts.mean(0)
    print(f"\nCentro GT existente: ({old_center[0]:.3f}, {old_center[1]:.3f}, {old_center[2]:.3f})")
    print(f"Centro GT nuevo:     ({new_center[0]:.3f}, {new_center[1]:.3f}, {new_center[2]:.3f})")
    dist = np.linalg.norm(old_center - new_center)
    if dist > 0.3:
        print(f"  ADVERTENCIA: centros separados {dist:.3f} m — verificar alineación")
    else:
        print(f"  Alineación OK (distancia centros: {dist:.3f} m)")

    np.save(args.output, pts)
    print(f"\nGuardado: {args.output}")
    print(f"\nSiguiente paso: actualizar gt_cloud_path en nbv_ppo_env_cfg.py:")
    print(f"  gt_cloud_path = \"/home/fondecyt/NBV/NBV_PPO/{args.output}\"")


if __name__ == "__main__":
    main()
