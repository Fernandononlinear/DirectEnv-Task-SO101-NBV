#!/usr/bin/env python3
"""
evaluate_coverage.py — Cobertura de una nube acumulada (scan real NBV) vs GT.

Métrica (igual que en simulación):
    coverage = |{p ∈ GT : ∃ q ∈ scan, ||p - q|| < δ}| / |GT|,   δ = 0.02 m

El scan es la nube acumulada por el octree durante la corrida NBV (guardada del
topic /nbv/semantic_pointcloud_0). El GT es la nube de la planta (data/ground_truth_*).
Ambos deben estar en el MISMO frame (base_link) — alinear el GT a la pose física
de la planta antes de comparar (ver --gt_offset o alineación ICP).

Uso:
    python scripts/evaluate_coverage.py --scan scan_NBV_rep1.ply --gt data/ground_truth_cloud.npy
    python scripts/evaluate_coverage.py --scan scan.pcd --gt data/gt_real.npy --delta 0.02
"""
import argparse
import os
import numpy as np


def load_cloud(path: str) -> np.ndarray:
    """Carga (N,3) float32 desde .npy / .ply / .pcd."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        return np.asarray(arr, dtype=np.float32)[:, :3]
    # .ply / .pcd → open3d si está disponible
    try:
        import open3d as o3d
    except ImportError:
        raise SystemExit(
            f"Para leer {ext} instala open3d (pip install open3d) o convierte a .npy")
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    if len(pts) == 0:
        raise SystemExit(f"Nube vacía: {path}")
    return pts


def coverage(gt: np.ndarray, scan: np.ndarray, delta: float) -> tuple[float, np.ndarray]:
    """Fracción de puntos GT con algún punto de scan a distancia < delta."""
    if len(scan) == 0:
        return 0.0, np.zeros(len(gt), dtype=bool)
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(scan)
        dist, _ = tree.query(gt, k=1, distance_upper_bound=delta)
        covered = np.isfinite(dist) & (dist < delta)
    except ImportError:
        # fallback O(N*M) por bloques (sin scipy)
        covered = np.zeros(len(gt), dtype=bool)
        B = 2048
        for i in range(0, len(gt), B):
            g = gt[i:i + B]
            d2 = ((g[:, None, :] - scan[None, :, :]) ** 2).sum(-1)
            covered[i:i + B] = (d2.min(1) < delta * delta)
    return float(covered.mean()), covered


def main():
    ap = argparse.ArgumentParser(description="Cobertura scan NBV vs GT")
    ap.add_argument("--scan", required=True, help="Nube acumulada (.npy/.ply/.pcd)")
    ap.add_argument("--gt", default="data/ground_truth_cloud.npy", help="GT (.npy/.ply/.pcd)")
    ap.add_argument("--delta", type=float, default=0.02, help="Umbral de cobertura [m]")
    ap.add_argument("--gt_offset", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                    metavar=("X", "Y", "Z"),
                    help="Traslación a aplicar al GT para alinearlo al frame del scan [m]")
    args = ap.parse_args()

    gt = load_cloud(args.gt) + np.array(args.gt_offset, dtype=np.float32)
    scan = load_cloud(args.scan)
    cov, covered = coverage(gt, scan, args.delta)

    print(f"GT:   {len(gt):>7} pts  ({args.gt})")
    print(f"Scan: {len(scan):>7} pts  ({args.scan})")
    print(f"delta = {args.delta} m")
    print(f"Cobertura = {cov*100:.2f} %   ({int(covered.sum())}/{len(gt)} pts GT cubiertos)")


if __name__ == "__main__":
    main()
