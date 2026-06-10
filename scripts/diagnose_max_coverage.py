#!/usr/bin/env python3
"""
Diagnóstico de cobertura máxima teórica del GT.

Calcula qué fracción del GT cloud es alcanzable desde cualquiera de las N
posiciones del cilindro NBV, asumiendo FOV LiDAR 360°×90° y SIN oclusión.
Esto da el límite superior físico de cobertura para cualquier política.

Uso:
    python scripts/diagnose_max_coverage.py
    python scripts/diagnose_max_coverage.py --gt data/ground_truth_cloud.npy --radius 2.0 --h_max 2.5 --n_heights 10
    python scripts/diagnose_max_coverage.py --gt data/ground_truth_cloud_v2.npy --h_max 3.5 --n_heights 12
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLANT_OFFSET = np.array([0.0, 3.5, 0.0])  # centro del cilindro (frame world env-0)


def build_cylinder_grid(radius, n_heights, h_max, n_theta=36, plant_offset=PLANT_OFFSET):
    """Reproduce la lógica de NbvPpoEnv._generate_cylinder_positions."""
    thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(0.1, h_max, n_heights)
    pairs = np.array([[t, z] for t in thetas for z in zs], dtype=np.float32)

    positions = np.zeros((len(pairs), 3), dtype=np.float32)
    positions[:, 0] = radius * np.cos(pairs[:, 0]) + plant_offset[0]
    positions[:, 1] = radius * np.sin(pairs[:, 0]) + plant_offset[1]
    positions[:, 2] = pairs[:, 1] + plant_offset[2]
    heights_per_pos = pairs[:, 1]
    return positions, heights_per_pos


def points_in_fov(sensor_pos, gt_points, max_range=10.0, vert_fov_deg=45.0):
    """
    Máscara booleana: GT points dentro del FOV LiDAR desde sensor_pos.

    FOV: 360° horizontal × ±vert_fov_deg vertical, rango ≤ max_range.
    No se modelan oclusiones — esta es la cota superior.
    """
    delta = gt_points - sensor_pos
    horiz_dist = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
    total_dist = np.sqrt(horiz_dist ** 2 + delta[:, 2] ** 2)
    elevation = np.degrees(np.arctan2(delta[:, 2], np.maximum(horiz_dist, 1e-6)))
    return (np.abs(elevation) <= vert_fov_deg) & (total_dist <= max_range)


def main():
    parser = argparse.ArgumentParser(description="Diagnóstico cobertura máxima teórica NBV")
    parser.add_argument("--gt", default="data/ground_truth_cloud.npy")
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--h_max", type=float, default=2.5)
    parser.add_argument("--n_heights", type=int, default=10)
    parser.add_argument("--n_theta", type=int, default=36)
    parser.add_argument("--delta", type=float, default=0.02, help="Delta cobertura (m)")
    parser.add_argument("--vert_fov", type=float, default=45.0, help="Semis-ángulo vertical FOV (deg)")
    parser.add_argument("--max_range", type=float, default=10.0)
    parser.add_argument("--out", default="diagnose_coverage.png")
    args = parser.parse_args()

    gt_cloud = np.load(args.gt).astype(np.float32)
    n_gt = len(gt_cloud)

    print(f"GT cloud: {n_gt} puntos  [{args.gt}]")
    for i, ax in enumerate("XYZ"):
        print(f"  {ax}: [{gt_cloud[:,i].min():.3f}, {gt_cloud[:,i].max():.3f}] m")

    positions, heights_per_pos = build_cylinder_grid(
        args.radius, args.n_heights, args.h_max, args.n_theta
    )
    n_pos = len(positions)
    print(f"\nCilindro: {args.n_theta} azimuths × {args.n_heights} alturas = {n_pos} posiciones")
    print(f"  r={args.radius} m  h=[0.1, {args.h_max}] m")

    ever_visible = np.zeros(n_gt, dtype=bool)
    coverage_per_height = {}
    per_position_coverage = np.zeros(n_pos)

    unique_heights = sorted(np.unique(np.round(heights_per_pos, 4)))

    for h in unique_heights:
        mask_h = np.abs(heights_per_pos - h) < 1e-3
        pos_at_h = positions[mask_h]
        visible_h = np.zeros(n_gt, dtype=bool)
        for pos_idx, p in zip(np.where(mask_h)[0], pos_at_h):
            fov_mask = points_in_fov(p, gt_cloud, args.max_range, args.vert_fov)
            visible_h |= fov_mask
            per_position_coverage[pos_idx] = fov_mask.sum() / n_gt * 100
        ever_visible |= visible_h
        coverage_per_height[h] = visible_h.sum() / n_gt * 100

    max_cov = ever_visible.sum() / n_gt * 100
    n_invisible = (~ever_visible).sum()

    print(f"\n{'='*60}")
    print(f"RESULTADO: Cobertura máxima teórica (sin oclusión, ±{args.vert_fov}° vertical)")
    print(f"{'='*60}")
    print(f"  Puntos visibles desde al menos 1 posición: {ever_visible.sum()} / {n_gt}")
    print(f"  Cobertura máxima:   {max_cov:.1f}%")
    print(f"  Nunca visibles:     {n_invisible} pts ({100-max_cov:.1f}%)")
    print(f"  Umbral éxito actual: 97%  →  {'ALCANZABLE ✓' if max_cov >= 97 else 'NO ALCANZABLE ✗ → reducir a ' + str(int(max_cov*0.95)) + '%'}")

    print(f"\n{'Altura sensor':>15}  {'% GT visible':>13}  {'vs 80%':>8}")
    for h in unique_heights:
        c = coverage_per_height[h]
        flag = "✓" if c >= 80 else " "
        print(f"  {h:>12.3f} m  {c:>12.1f}%  {flag}")

    # Per-position mean coverage (azimuth average at each height)
    mean_cov_by_height = {h: per_position_coverage[np.abs(heights_per_pos - h) < 1e-3].mean()
                          for h in unique_heights}
    print(f"\nCobertura PROMEDIO por posición (media azimutal):")
    for h in unique_heights:
        print(f"  h={h:.3f} m  {mean_cov_by_height[h]:.1f}% promedio por posición")

    # ── Figuras ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. Cumulative coverage gain by adding heights from bottom up
    hs_sorted = unique_heights
    cumul_visible = np.zeros(n_gt, dtype=bool)
    cumul_cov = []
    for h in hs_sorted:
        mask_h = np.abs(heights_per_pos - h) < 1e-3
        for p in positions[mask_h]:
            cumul_visible |= points_in_fov(p, gt_cloud, args.max_range, args.vert_fov)
        cumul_cov.append(cumul_visible.sum() / n_gt * 100)
    axes[0].plot(hs_sorted, cumul_cov, "o-", color="steelblue")
    axes[0].axhline(y=97, color="red", linestyle="--", label="97% (umbral actual)")
    axes[0].axhline(y=80, color="orange", linestyle="--", label="80% (paper benchmark)")
    axes[0].set_xlabel("Altura máxima incluida (m)")
    axes[0].set_ylabel("Cobertura acumulada (%)")
    axes[0].set_title("Cobertura acumulada al agregar alturas (bottom-up)")
    axes[0].legend(fontsize=8)
    axes[0].set_ylim([0, 105])
    axes[0].grid(True, alpha=0.3)

    # 2. Coverage per isolated height level
    hs = [h for h in unique_heights]
    cvs = [coverage_per_height[h] for h in hs]
    axes[1].barh(hs, cvs, height=min(0.15, (max(hs)-min(hs))/len(hs)*0.7), color="steelblue")
    axes[1].axvline(x=80, color="orange", linestyle="--", label="80%")
    axes[1].axvline(x=97, color="red", linestyle="--", label="97%")
    axes[1].set_xlabel("% GT visible desde esa altura")
    axes[1].set_ylabel("Altura sensor (m)")
    axes[1].set_title("Cobertura GT por altura (todas las pos. azimutales)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # 3. GT cloud: visible vs never-visible (X-Z view)
    vis = gt_cloud[ever_visible]
    hid = gt_cloud[~ever_visible]
    axes[2].scatter(vis[:, 0], vis[:, 2], c="green", s=1, alpha=0.3,
                    label=f"Visible ({len(vis)})")
    if len(hid):
        axes[2].scatter(hid[:, 0], hid[:, 2], c="red", s=4, alpha=0.9,
                        label=f"Nunca visible ({len(hid)})")
    axes[2].set_xlabel("X (m)")
    axes[2].set_ylabel("Z/Altura (m)")
    axes[2].set_title("GT: puntos visibles vs nunca visibles (vista X-Z)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"\nFigura guardada: {args.out}")


if __name__ == "__main__":
    main()
